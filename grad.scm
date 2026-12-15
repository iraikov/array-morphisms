;;; array-morphisms-grad.scm
;;; Automatic Differentiation Infrastructure
;;;
;;; Provides gradient tracking on morph-variables and a reverse-mode
;;; backward pass.  Gradients are themselves lazy morphisms: every
;;; backward rule is expressed in terms of the existing lazy morphism
;;; combinators (morph*, morph+, morph-reduce, morph-transpose, ...).
;;; No realize call is made during symbolic differentiation.
;;;
;;; The only allocation that occurs during a standard backward! call
;;; is morph-ones-like, which builds the scalar seed gradient once.
;;;
;;; Design: MoA principle: gradients are morphisms, not matrices.
;;;   - Backward graph is a morphism-expr tree of the same kind as
;;;     the forward graph.
;;;   - Zero-copy structural ops (reshape, transpose) propagate
;;;     through gradient ops: the gradient of a reshape is another
;;;     morph-reshape backed by the same flat index function.
;;;   - The realization engine and context.scm memory-reuse
;;;     infrastructure apply uniformly to forward and backward trees.
;;;
;;; var-matmul backward is fully lazy: morph-transpose produces a zero-copy
;;; strided view, and the realization engine routes strided matmul operands
;;; through execute-scheme-gemm (stride-aware) via the gemm-strided dispatch
;;; tag in blas-compat.scm.

(module array-morphisms-grad

  (;; Variable type predicate
   morph-variable?

   ;; Construction
   make-var

   ;; Accessors
   var-name
   var-value
   var-grad
   var-requires-grad?

   ;; Gradient management
   zero-grad!
   accumulate-grad!

   ;; Read-only accessors for integration modules
   var-parents
   var-grad-fn

   ;; Record mutators (needed for testing/injection of custom grad-fns)
   morph-variable-grad-fn-set!
   morph-variable-parents-set!
   morph-variable-value-set!

   ;; Utilities (no realization)
   morph-ones-like
   reduce-sum-to

   ;; Gradient-tracking operations - all return morph-variable
   var+
   var-
   var*
   var/
   var-pow
   var-sqrt
   var-exp
   var-log
   var-sin
   var-cos
   var-negate
   var-abs
   var-relu
   var-where
   var-max
   var-min
   var-clamp
   var-sigmoid
   var-tanh
   var-sum
   var-mean
   var-reshape
   var-stop-gradient
   var-transpose
   var-matmul
   var-lift
   var-scan
   scan-gradient
   var-gather
   var-gather-along
   var-reduce-by-index
   var-reduce-by-index-along

   ;; Backward pass
   backward!
   topo-sort)

  (import scheme (chicken base))
  (import (only srfi-1 iota any filter every map fold take drop make-list))
  (import (only srfi-4
                make-f64vector
                f32vector? f64vector? s32vector? s64vector?
                f32vector-length f64vector-length
                s32vector-length s64vector-length
                f32vector-set! f64vector-set!
                s32vector-set! s64vector-set!
                u32vector-set! u64vector-set!))
  (import (only srfi-69
                make-hash-table
                hash-table-ref/default
                hash-table-set!))
  (import datatype matchable)
  (import array-morphisms-core)
  (import array-morphisms-index-fn)
  (import array-morphisms-basic-ops)
  (import array-morphisms-structural-ops)
  (import array-morphisms-blas-exec)
  (import array-morphisms-lift)


;;;; ============================================================
;;;; morph-variable Record Type
;;;;
;;;; Wraps a morphism with gradient state.  All gradient values
;;;; are lazy morphisms. Realization is deferred until the user
;;;; explicitly calls realize on var-grad.
;;;; ============================================================

(define-record morph-variable
  name 
  value         ; morphism (abstract or concrete): the forward value
  grad          ; accumulated gradient, itself a morphism (#f before backward!)
  requires-grad ; boolean: leaf inputs that need derivatives set this #t
  grad-fn       ; backward closure (grad-out-morphism -> void), or #f for leaves
  parents)      ; list of parent morph-variable nodes for graph traversal


;;;; ============================================================
;;;; Public Constructors and Accessors
;;;; ============================================================

(define (make-var m #!optional (rg #f))
  "Create a gradient-tracking variable wrapping morphism m.
   rg: if #t, gradients will be accumulated into this variable."
  (unless (array-morphism? m)
    (error "make-var: value must be an array morphism" m))
  (make-morph-variable (gensym 'morph-var) m #f rg #f '()))

(define (var-name v)
  "Extract the name of a morph-variable."
  (morph-variable-name v))

(define (var-value v)
  "Extract the morphism value from a variable."
  (morph-variable-value v))

(define (var-grad v)
  "Extract the accumulated gradient morphism, or #f if not yet computed."
  (morph-variable-grad v))

(define (var-requires-grad? v)
  "True if gradients will be computed for this variable."
  (morph-variable-requires-grad v))


;;;; ============================================================
;;;; Gradient Management
;;;; ============================================================

(define (zero-grad! v)
  "Reset accumulated gradient to #f."
  (morph-variable-grad-set! v #f))

(define (accumulate-grad! v g)
  "Add lazy morphism g to v's accumulated gradient.
   First call: sets gradient directly.
   Subsequent calls: combines via morph+ (lazy, no realization).
   g is first given the gradient dtype of v's value, so that the
   gradient of an f32 variable stays f32 even when the backward rule
   mixes in f64 terms."
  (let* ((existing (morph-variable-grad v))
         (dtype    (effective-grad-dtype
                    (morph-dtype (morph-variable-value v))))
         (g        (if (eq? (morph-dtype g) dtype) g (morph-cast g dtype))))
    (morph-variable-grad-set!
     v (if existing (morph+ existing g) g))))

(define (grad-requires? vs)
  "True if any variable in vs has requires-grad=#t."
  (any var-requires-grad? vs))


;;;; ============================================================
;;;; Utility: effective-grad-dtype
;;;; ============================================================

(define (effective-grad-dtype dtype)
  "Return floating-point dtype suitable for gradient accumulation.
   Integer dtypes are promoted to f64."
  (if (dtype-floating? dtype) dtype 'f64))


;;;; ============================================================
;;;; Utility: morph-ones-like
;;;;
;;;; Creates a concrete-array of ones matching the shape+dtype of
;;;; the given morphism.  morph-shape works on abstract morphisms
;;;; without triggering realization.  This is the only concrete
;;;; allocation in a standard backward! call (used once for seed).
;;;; ============================================================

(define (morph-ones-like m)
  "Create a concrete-array of ones with same shape as m.
   Integer dtypes are promoted to f64 for gradient arithmetic."
  (let* ((shape (morph-shape m))
         (dtype (effective-grad-dtype (morph-dtype m)))
         (n     (shape-size shape))
         (data  (allocate-typed-vector dtype n)))
    (let loop ((i 0))
      (when (< i n)
        (typed-vector-set! data dtype i 1.0)
        (loop (+ i 1))))
    (make-morphism data (vector->list shape) dtype)))


;;;; ============================================================
;;;; Utility: reduce-sum-to
;;;;
;;;; Reduces gradient morphism g to match target-shape by summing
;;;; over broadcast/extra dimensions.  Purely lazy: morph-reduce
;;;; returns a reduction-morphism; morph-shape reads stored metadata
;;;; without triggering realization.
;;;; ============================================================

(define (reduce-sum-to g target-shape)
  "Sum gradient morphism g over axes not present in target-shape.
   Handles leading extra dims and broadcast (size-1) dims.
   Returns a lazy morphism."
  (let* ((g-shape (morph-shape g))
         (g-rank  (vector-length g-shape))
         (t-vec   (if (vector? target-shape)
                      target-shape
                      (list->vector target-shape)))
         (t-rank  (vector-length t-vec)))

    ;; Step 1: sum over leading extra dimensions (g has more axes than target)
    (let* ((extra (- g-rank t-rank))
           (g1    (if (> extra 0)
                      (morph-reduce 'sum g (iota extra))
                      g)))

      ;; Step 2: sum over broadcast axes (target has 1, gradient has > 1)
      (let loop ((k       0)
                 (cur     g1)
                 (cur-shp (morph-shape g1)))
        (if (>= k t-rank)
            cur
            (let ((t-dim (vector-ref t-vec k))
                  (g-dim (vector-ref cur-shp k)))
              (if (and (= t-dim 1) (> g-dim 1))
                  ;; Sum axis k with keepdims=#t so shape stays consistent
                  (let* ((r   (morph-reduce 'sum cur (list k) #t)))
                    (loop (+ k 1) r (morph-shape r)))
                  (loop (+ k 1) cur cur-shp))))))))


;;;; ============================================================
;;;; Internal: broadcast-grad
;;;;
;;;; Inverse of reduction: expands a gradient back to full input shape.
;;;; Used by var-sum and var-mean backward rules.
;;;; All operations return lazy morphisms.
;;;; ============================================================

(define (broadcast-grad g x-morph input-shape reduced-axes keepdims?)
  "Broadcast gradient g back to input-shape.
   keepdims? #t: g already has 1s at reduced positions, just broadcast.
   keepdims? #f: g has lower rank; insert 1s at reduced positions first.
   Returns a lazy morphism."
  (let ((ones-x (morph-ones-like x-morph)))
    (if keepdims?
        ;; g has 1s at reduced positions: morph* broadcasts to full size
        (morph* g ones-x)
        ;; g has lower rank: reshape to insert 1s, then broadcast
        (let* ((in-rank (vector-length input-shape))
               (expanded-shape
                (list->vector
                 (map (lambda (i)
                        (if (member i reduced-axes) 1
                            (vector-ref input-shape i)))
                      (iota in-rank)))))
          (morph* (morph-reshape g expanded-shape) ones-x)))))


;;;; ============================================================
;;;; Internal: compute-reduction-n
;;;; ============================================================

(define (compute-reduction-n x-shape axes)
  "Product of sizes of the reduced axes (denominator for mean backward)."
  (apply * (map (lambda (a) (vector-ref x-shape a)) axes)))


;;;; ============================================================
;;;; Internal: morph-sign
;;;;
;;;; Sign function via morph-map. Returns a lazy morphism-expr.
;;;; ============================================================

(define (morph-sign m)
  "Element-wise sign: -1.0 / 0.0 / 1.0.  Returns a lazy morphism."
  (morph-map (lambda (x)
               (cond ((> x 0.0)  1.0)
                     ((< x 0.0) -1.0)
                     (else        0.0)))
             m))


;;;; ============================================================
;;;; Binary Arithmetic Operations
;;;; ============================================================

(define (var+ v1 v2)
  "Gradient-tracking element-wise addition.
   d/dx1 = reduce-sum-to(g, shape(x1))
   d/dx2 = reduce-sum-to(g, shape(x2))"
  (let* ((x1  (var-value v1))
         (x2  (var-value v2))
         (rg  (grad-requires? (list v1 v2)))
         (out (make-var (morph+ x1 x2) rg)))
    (when rg
      (morph-variable-parents-set! out
        (filter var-requires-grad? (list v1 v2)))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (when (var-requires-grad? v1)
            (accumulate-grad! v1 (reduce-sum-to g (morph-shape x1))))
          (when (var-requires-grad? v2)
            (accumulate-grad! v2 (reduce-sum-to g (morph-shape x2)))))))
    out))

(define (var- v1 v2)
  "Gradient-tracking element-wise subtraction.
   d/dx1 = reduce-sum-to(g, shape(x1))
   d/dx2 = reduce-sum-to(-g, shape(x2))"
  (let* ((x1  (var-value v1))
         (x2  (var-value v2))
         (rg  (grad-requires? (list v1 v2)))
         (out (make-var (morph- x1 x2) rg)))
    (when rg
      (morph-variable-parents-set! out
        (filter var-requires-grad? (list v1 v2)))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (when (var-requires-grad? v1)
            (accumulate-grad! v1 (reduce-sum-to g (morph-shape x1))))
          (when (var-requires-grad? v2)
            (accumulate-grad! v2
              (reduce-sum-to (morph-negate g) (morph-shape x2)))))))
    out))

(define (var* v1 v2)
  "Gradient-tracking element-wise multiplication (product rule).
   d/dx1 = reduce-sum-to(g * x2, shape(x1))
   d/dx2 = reduce-sum-to(g * x1, shape(x2))"
  (let* ((x1  (var-value v1))
         (x2  (var-value v2))
         (rg  (grad-requires? (list v1 v2)))
         (out (make-var (morph* x1 x2) rg)))
    (when rg
      (morph-variable-parents-set! out
        (filter var-requires-grad? (list v1 v2)))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let ((x1 (var-value v1))
                (x2 (var-value v2)))
            (when (var-requires-grad? v1)
              (accumulate-grad! v1
                (reduce-sum-to (morph* g x2) (morph-shape x1))))
            (when (var-requires-grad? v2)
              (accumulate-grad! v2
                (reduce-sum-to (morph* g x1) (morph-shape x2))))))))
    out))

(define (var/ v1 v2)
  "Gradient-tracking element-wise division (quotient rule).
   d/dx1 = reduce-sum-to(g / x2, shape(x1))
   d/dx2 = reduce-sum-to(-g * x1 / x2^2, shape(x2))"
  (let* ((x1  (var-value v1))
         (x2  (var-value v2))
         (rg  (grad-requires? (list v1 v2)))
         (out (make-var (morph/ x1 x2) rg)))
    (when rg
      (morph-variable-parents-set! out
        (filter var-requires-grad? (list v1 v2)))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let ((x1 (var-value v1))
                (x2 (var-value v2)))
            (when (var-requires-grad? v1)
              (accumulate-grad! v1
                (reduce-sum-to (morph/ g x2) (morph-shape x1))))
            (when (var-requires-grad? v2)
              (accumulate-grad! v2
                (reduce-sum-to
                 (morph* (morph-negate g)
                         (morph/ x1 (morph* x2 x2)))
                 (morph-shape x2))))))))
    out))

(define (var-pow v1 v2)
  "Gradient-tracking element-wise exponentiation.
   d/dx1 = g * x2 * x1^(x2-1)
   d/dx2 = g * x1^x2 * log(x1)"
  (let* ((x1  (var-value v1))
         (x2  (var-value v2))
         (rg  (grad-requires? (list v1 v2)))
         (out (make-var (morph-pow x1 x2) rg)))
    (when rg
      (morph-variable-parents-set! out
        (filter var-requires-grad? (list v1 v2)))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let ((x1 (var-value v1))
                (x2 (var-value v2)))
            (when (var-requires-grad? v1)
              (let* ((one (morph-from-list '(1.0) '(1)
                                           (effective-grad-dtype (morph-dtype x2))))
                     (dx1 (morph* g (morph* x2 (morph-pow x1 (morph- x2 one))))))
                (accumulate-grad! v1 (reduce-sum-to dx1 (morph-shape x1)))))
            (when (var-requires-grad? v2)
              (let ((dx2 (morph* g (morph* (morph-pow x1 x2) (morph-log x1)))))
                (accumulate-grad! v2 (reduce-sum-to dx2 (morph-shape x2)))))))))
    out))


;;;; ============================================================
;;;; Unary Transcendental Operations
;;;;
;;;; For exp and sqrt, the backward rule reuses the forward output
;;;; morphism (out-morph) without realizing it.  When the gradient
;;;; is eventually realized, the engine evaluates exp(x)/sqrt(x)
;;;; as part of the combined expression, enabling forward-backward
;;;; fusion.
;;;; ============================================================

(define (var-sqrt v)
  "Gradient-tracking square root.
   d/dx = g / (2 * sqrt(x)) uses out-morph = sqrt(x) [lazy]"
  (let* ((x         (var-value v))
         (rg        (var-requires-grad? v))
         (out-morph (morph-sqrt x))
         (out       (make-var out-morph rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let* ((x-now   (var-value v))
                 (out-now (morph-sqrt x-now))
                 (two     (morph-from-list '(2.0) '(1)
                                               (effective-grad-dtype
                                                (morph-dtype x-now))))
                 (dx      (morph/ g (morph* two out-now))))
            (accumulate-grad! v dx)))))
    out))

(define (var-exp v)
  "Gradient-tracking exponential.
   d/dx = g * exp(x) uses out-morph = exp(x) [lazy]"
  (let* ((x         (var-value v))
         (rg        (var-requires-grad? v))
         (out-morph (morph-exp x))
         (out       (make-var out-morph rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let* ((x-now   (var-value v))
                 (out-now (morph-exp x-now)))
            (accumulate-grad! v (morph* g out-now))))))
    out))

(define (var-log v)
  "Gradient-tracking natural logarithm.
   d/dx = g / x  [lazy]"
  (let* ((x   (var-value v))
         (rg  (var-requires-grad? v))
         (out (make-var (morph-log x) rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let ((x (var-value v)))
            (accumulate-grad! v (morph/ g x))))))
    out))

(define (var-sin v)
  "Gradient-tracking sine.
   d/dx = g * cos(x)  [lazy]"
  (let* ((x   (var-value v))
         (rg  (var-requires-grad? v))
         (out (make-var (morph-sin x) rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let ((x (var-value v)))
            (accumulate-grad! v (morph* g (morph-cos x)))))))
    out))

(define (var-cos v)
  "Gradient-tracking cosine.
   d/dx = -g * sin(x)  [lazy]"
  (let* ((x   (var-value v))
         (rg  (var-requires-grad? v))
         (out (make-var (morph-cos x) rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let ((x (var-value v)))
            (accumulate-grad! v (morph-negate (morph* g (morph-sin x))))))))
    out))


;;;; ============================================================
;;;; Unary Arithmetic Operations
;;;; ============================================================

(define (var-negate v)
  "Gradient-tracking negation.  d/dx = -g  [lazy]"
  (let* ((x   (var-value v))
         (rg  (var-requires-grad? v))
         (out (make-var (morph-negate x) rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (accumulate-grad! v (morph-negate g)))))
    out))

(define (var-abs v)
  "Gradient-tracking absolute value.  d/dx = g * sign(x)  [lazy]"
  (let* ((x   (var-value v))
         (rg  (var-requires-grad? v))
         (out (make-var (morph-abs x) rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let ((x (var-value v)))
            (accumulate-grad! v (morph* g (morph-sign x)))))))
    out))



(define (var-where c a b)
  "Gradient-tracking selection (see morph-where): the element of a where
   c is not zero, else the element of b.  c is a variable or a morphism
   and gets no gradient.  The gradient of a is g where c is not zero and 0
   elsewhere, summed to a's shape; that of b the other way round."
  (let* ((cv  (if (morph-variable? c) (var-value c) c))
         (x   (var-value a))
         (y   (var-value b))
         (rg  (grad-requires? (list a b)))
         (out (make-var (morph-where cv x y) rg)))
    (when rg
      (morph-variable-parents-set! out (filter var-requires-grad? (list a b)))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let ((zero (make-morphism (make-f64vector 1 0.0) '() 'f64)))
            (when (var-requires-grad? a)
              (accumulate-grad! a (reduce-sum-to (morph-where cv g zero) (morph-shape x))))
            (when (var-requires-grad? b)
              (accumulate-grad! b (reduce-sum-to (morph-where cv zero g) (morph-shape y))))))))
    out))

(define (var-max a b)
  "Gradient-tracking element-wise maximum (see morph-max); the gradient
   goes to the argument selected."
  (var-where (morph>= (var-value a) (var-value b)) a b))

(define (var-min a b)
  "Gradient-tracking element-wise minimum (see morph-min)."
  (var-where (morph<= (var-value a) (var-value b)) a b))

(define (var-clamp x lo hi)
  "Gradient-tracking clamp (see morph-clamp): x where it lies between lo
   and hi, which receive the gradient where they are selected."
  (var-where (morph< (var-value x) (var-value lo)) lo
             (var-where (morph> (var-value x) (var-value hi)) hi x)))

(define (var-relu v)
  "Gradient-tracking ReLU.  d/dx = g * heaviside(x)  [lazy]"
  (let* ((x   (var-value v))
         (rg  (var-requires-grad? v))
         (out (make-var (morph-relu x) rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let ((x (var-value v)))
            (accumulate-grad! v
              (morph* g (morph-map (lambda (xv) (if (> xv 0.0) 1.0 0.0)) x)))))))
    out))

(define (var-sigmoid v)
  "Gradient-tracking sigmoid.  d/dx = g * s * (1-s) where s=sigmoid(x)  [lazy]"
  (let* ((x   (var-value v))
         (rg  (var-requires-grad? v))
         (out (make-var (morph-sigmoid x) rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let ((s (var-value out)))
            (accumulate-grad! v
              (morph* g (morph-map (lambda (sv) (* sv (- 1.0 sv))) s)))))))
    out))

(define (var-tanh v)
  "Gradient-tracking tanh.  d/dx = g * (1 - t^2) where t=tanh(x)  [lazy]"
  (let* ((x   (var-value v))
         (rg  (var-requires-grad? v))
         (out (make-var (morph-tanh-am x) rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let ((t (var-value out)))
            (accumulate-grad! v
              (morph* g (morph-map (lambda (tv) (- 1.0 (* tv tv))) t)))))))
    out))


;;;; ============================================================
;;;; Reduction Operations
;;;; ============================================================

(define (var-sum v #!optional (axes '()) (keepdims? #f))
  "Gradient-tracking sum reduction.
   Backward: broadcast gradient back to input shape via broadcast-grad."
  (let* ((x        (var-value v))
         (x-shape  (morph-shape x))
         (x-rank   (vector-length x-shape))
         (norm-axes (if (null? axes)
                        (iota x-rank)
                        (map (lambda (a) (normalize-axis a x-rank)) axes)))
         (rg  (var-requires-grad? v))
         (out (make-var (morph-reduce 'sum x axes keepdims?) rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (accumulate-grad! v
            (broadcast-grad g x x-shape norm-axes keepdims?)))))
    out))

(define (var-mean v #!optional (axes '()) (keepdims? #f))
  "Gradient-tracking mean reduction.
   Backward: broadcast gradient / n back to input shape."
  (let* ((x        (var-value v))
         (x-shape  (morph-shape x))
         (x-rank   (vector-length x-shape))
         (norm-axes (if (null? axes)
                        (iota x-rank)
                        (map (lambda (a) (normalize-axis a x-rank)) axes)))
         (n        (compute-reduction-n x-shape norm-axes))
         (n-morph  (morph-from-list (list (exact->inexact n)) '(1)
                                    (effective-grad-dtype (morph-dtype x))))
         (rg  (var-requires-grad? v))
         (out (make-var (morph-reduce 'mean x axes keepdims?) rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (accumulate-grad! v
            (morph/ (broadcast-grad g x x-shape norm-axes keepdims?)
                    n-morph)))))
    out))


;;;; ============================================================
;;;; Structural Operations
;;;;
;;;; These use zero-copy affine index functions in both directions.
;;;; No realization occurs in the backward pass. Gradient morphisms
;;;; are views backed by the same index-function machinery.
;;;; ============================================================

(define (var-stop-gradient v)
  "The values of v, through which no gradient flows: a variable that does
   not require grad, over (morph-stop-gradient (var-value v)).  backward!
   stops at it because it has no parents, and ssa-vjp stops at the
   stop-gradient view in the morphism graph."
  (make-var (morph-stop-gradient (var-value v)) #f))

(define (var-reshape v new-shape)
  "Gradient-tracking reshape.
   Backward: morph-reshape(g, original-shape) [zero-copy view]"
  (let* ((x       (var-value v))
         (x-shape (morph-shape x))
         (rg      (var-requires-grad? v))
         (out     (make-var (morph-reshape x new-shape) rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (accumulate-grad! v (morph-reshape g x-shape)))))
    out))

(define (var-transpose v perm)
  "Gradient-tracking transpose.
   Backward: morph-transpose(g, inverse-perm) [zero-copy view]"
  (let* ((x        (var-value v))
         (inv-perm (invert-permutation perm))
         (rg       (var-requires-grad? v))
         (out      (make-var (morph-transpose x perm) rg)))
    (when rg
      (morph-variable-parents-set! out (list v))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (accumulate-grad! v (morph-transpose g inv-perm)))))
    out))


;;;; ============================================================
;;;; Scans
;;;; ============================================================

(define (var-scan op v axis #!key (exclusive? #f) (reverse? #f) (init #f))
  "Gradient-tracking scan along axis (see morph-scan).  init, when given,
   is a variable.  For a sum, dv is the cumulative sum of g in the opposite
   direction, inclusive or exclusive as the scan, and dinit the sum of g
   along axis, taken from the inclusive cumulative sum of g in the opposite
   direction at its last position.  Products, maxima and minima have the
   gradients of scan-gradient.  A combine-expression scan of a variable
   that requires grad is an error."
  (let* ((rg  (grad-requires? (if init (list v init) (list v))))
         (_   (when (and rg (not (memq op '(sum prod max min))))
                (error "var-scan: a scan with a combine expression has no gradient" op)))
         (x   (var-value v))
         (ax  (normalize-axis axis (vector-length (morph-shape x))))
         (out (make-var (morph-scan op x ax exclusive?: exclusive? reverse?: reverse?
                                    init: (and init (var-value init)))
                        rg)))
    (when rg
      (morph-variable-parents-set! out (filter var-requires-grad? (if init (list v init) (list v))))
      (morph-variable-grad-fn-set! out
        (lambda (g)
         (if (not (eq? op 'sum))
          (let ((d (scan-gradient (eager-scan-ops ax (morph-dtype x)) op (morph-shape x) (morph-dtype x)
                                  ax exclusive? reverse? #f g x (var-value out)
                                  (and init (var-value init)))))
            (when (var-requires-grad? v) (accumulate-grad! v (car d)))
            (when (and init (var-requires-grad? init)) (accumulate-grad! init (cdr d))))
          (begin
          (when (var-requires-grad? v)
            (accumulate-grad! v (morph-scan 'sum g ax exclusive?: exclusive? reverse?: (not reverse?))))
          (when (and init (var-requires-grad? init))
            (let* ((shape (vector->list (morph-shape x)))
                   (pos   (if reverse? (- (list-ref shape ax) 1) 0))
                   (whole (morph-scan 'sum g ax reverse?: (not reverse?))))
              (accumulate-grad!
               init
               (morph-reshape (morph-slice whole
                                           (map (lambda (k) (if (= k ax) pos 0)) (iota (length shape)))
                                           (map (lambda (k d) (if (= k ax) (+ pos 1) d))
                                                (iota (length shape)) shape))
                              (morph-shape (var-value init)))))))))))
    out))

;;;; ============================================================
;;;; Gathers and reductions by index
;;;;
;;;; The gradient of a gather is the reduction by index with + of the
;;;; output gradient into zeros of the source's shape, and the gradient of
;;;; a reduction by index with + is the output gradient for dest and its
;;;; gather for the values.  Indices get no gradient.
;;;; ============================================================

;; The array of indices, which may be given as a variable or an array.
(define (index-array who indices)
  (cond ((morph-variable? indices) (var-value indices))
        ((array-morphism? indices) indices)
        (else (error who "indices must be an array morphism or a variable" indices))))

;; A concrete array of zeros with the shape of m and the dtype of g.
(define (grad-zeros-like m g)
  (let* ((shape (morph-shape m))
         (dtype (morph-dtype g)))
    (make-morphism (allocate-typed-vector dtype (shape-size shape)) (vector->list shape) dtype)))

(define (var-gather v indices #!key (axis 0) (batch-dims 0) (mode 'error) (fill 0))
  "Gradient-tracking gather (see morph-gather).  indices is an array or a
   variable and gets no gradient.  Backward: dv is the reduction by index
   with + of g into zeros of v's shape, along the same axis and batch
   axes; the positions a gather in mode fill read as fill get nothing."
  (let* ((x   (var-value v))
         (ids (index-array 'var-gather indices))
         (rg  (var-requires-grad? v))
         (out (make-var (morph-gather x ids axis: axis batch-dims: batch-dims mode: mode fill: fill) rg)))
    (when rg
      (let ((ax (normalize-axis axis (vector-length (morph-shape x)))))
        (morph-variable-parents-set! out (list v))
        (morph-variable-grad-fn-set! out
          (lambda (g)
            (accumulate-grad! v (morph-reduce-by-index '+ (grad-zeros-like x g) ids g
                                                       axis: ax batch-dims: batch-dims
                                                       mode: (if (eq? mode 'fill) 'skip 'error)))))))
    out))

(define (var-gather-along v indices axis #!key (mode 'error) (fill 0))
  "Gradient-tracking gather along an axis (see morph-gather-along).
   Backward: dv is (morph-reduce-by-index-along + zeros indices g axis)."
  (let* ((x   (var-value v))
         (ids (index-array 'var-gather-along indices))
         (rg  (var-requires-grad? v))
         (out (make-var (morph-gather-along x ids axis mode: mode fill: fill) rg)))
    (when rg
      (let ((ax (normalize-axis axis (vector-length (morph-shape x)))))
        (morph-variable-parents-set! out (list v))
        (morph-variable-grad-fn-set! out
          (lambda (g)
            (accumulate-grad! v (morph-reduce-by-index-along '+ (grad-zeros-like x g) ids g ax
                                                             mode: (if (eq? mode 'fill) 'skip 'error)))))))
    out))

;; The shared part of var-reduce-by-index and var-reduce-by-index-along:
;; build is the forward constructor of (dest-morphism value-morphism), and
;; gather the backward one of (g) for the values.
(define (var-reduce-by-index* who op dest vals build gather)
  (let ((rg (grad-requires? (list dest vals))))
    (when (and rg (not (eq? op '+)))
      (error who "a reduction by index with * , max or min has no gradient" op))
    (let ((out (make-var (build (var-value dest) (var-value vals)) rg)))
      (when rg
        (morph-variable-parents-set! out (filter var-requires-grad? (list dest vals)))
        (morph-variable-grad-fn-set! out
          (lambda (g)
            (when (var-requires-grad? dest) (accumulate-grad! dest g))
            (when (var-requires-grad? vals) (accumulate-grad! vals (gather g))))))
      out)))

(define (var-reduce-by-index op dest indices vals #!key (axis 0) (batch-dims 0) (mode 'error)
                             (order 'sequential))
  "Gradient-tracking reduction by index (see morph-reduce-by-index); dest
   and vals are variables, indices an array or a variable.  Backward, for
   op +: ddest is g and dvals the gather of g by indices (0 where the
   reduction skipped a value).  With *, max or min, a dest or vals that
   requires grad is an error."
  (let* ((ids (index-array 'var-reduce-by-index indices))
         (ax  (normalize-axis axis (vector-length (morph-shape (var-value dest))))))
    (var-reduce-by-index* 'var-reduce-by-index op dest vals
                          (lambda (d x) (morph-reduce-by-index op d ids x axis: ax batch-dims: batch-dims
                                                               mode: mode order: order))
                          (lambda (g) (morph-gather g ids axis: ax batch-dims: batch-dims
                                                    mode: (if (eq? mode 'skip) 'fill 'error) fill: 0)))))

(define (var-reduce-by-index-along op dest indices vals axis #!key (mode 'error) (order 'sequential))
  "Gradient-tracking reduction by index along an axis (see
   morph-reduce-by-index-along); the gradients are those of
   var-reduce-by-index with gather-along."
  (let* ((ids (index-array 'var-reduce-by-index-along indices))
         (ax  (normalize-axis axis (vector-length (morph-shape (var-value dest))))))
    (var-reduce-by-index* 'var-reduce-by-index-along op dest vals
                          (lambda (d x) (morph-reduce-by-index-along op d ids x ax mode: mode order: order))
                          (lambda (g) (morph-gather-along g ids ax mode: (if (eq? mode 'skip) 'fill 'error)
                                                          fill: 0)))))

;; The operations of scan-gradient on morphisms, for a scan along axis
;; whose result has dtype dtype.
(define (eager-scan-ops axis dtype)
  (lambda (name . args)
    (case name
      ((scan) (apply (lambda (v shape op excl? rev? init aux)
                       (morph-scan op v axis exclusive?: excl? reverse?: rev? init: init aux: aux))
                     args))
      ((slice) (apply (lambda (v start end shape) (morph-slice v start end)) args))
      ((concat) (morph-concat (car args) axis))
      ((reshape) (morph-reshape (car args) (cadr args)))
      ((mul) (morph* (car args) (cadr args)))
      ((sub) (morph- (car args) (cadr args)))
      ((add-init) (morph+ (car args) (cadr args)))
      ((mask) (apply (lambda (rel a b shape) (morph-cast ((if (eq? rel 'gt) morph> morph<) a b) dtype)) args))
      ((const) (apply (lambda (value shape)
                        (morph-from-list (make-list (fold * 1 (vector->list shape)) value) shape dtype))
                      args))
      (else (error "eager-scan-ops: unknown operation" name)))))


;; The gradients of a prod, max or min scan, written once over a set of
;; operations so that the eager and the SSA backward passes compute the
;; same formulas.  ops is a procedure called as
;;   (ops 'scan v shape op exclusive? reverse? init aux)  a scan of v
;;   (ops 'slice v start end shape)                       v[start, end)
;;   (ops 'concat vs shape)                               along the scan's axis
;;   (ops 'reshape v shape)
;;   (ops 'mul a b shape) and (ops 'sub a b shape)
;;   (ops 'mask rel a b shape)  1 where (rel a b) holds and 0 elsewhere,
;;                              rel gt or lt, in the scan's dtype
;;   (ops 'const value shape)   an array filled with value
;;   (ops 'add-init a b)        a + b, two arrays of the seed's shape
;; where shapes are vectors and start and end lists.
;;
;; For an inclusive forward scan y of x with seed s:
;;   prod:    dx = E * S, E the exclusive product scan of x (from s), and
;;            S_k = g_k + x_{k+1} S_{k+1} (a recurrence run from the end),
;;            so no element is divided by; ds = x_0 S_0.
;;   max/min: m_k = 1 when element k replaces the running value (x_k > y_{k-1}
;;            for max, as the forward step decides; 1 for the first element
;;            without a seed), T_k the sum of g over the positions element k
;;            holds (T_k = g_k + T_{k+1} while element k+1 does not replace
;;            it, else g_k), dx = m T, ds = (1 - m_0) T_0.
;; An exclusive scan is an inclusive one shifted by one position: g moves
;; back by one, and the seed also receives the first element of g.  A
;; reversed scan reverses every shift.
(define (scan-gradient ops op shape dtype axis excl? rev? swapped? g x y init)
  "The gradients (dx . dinit) of the scan with op prod, max or min, the
   given flags and the incoming gradient g, of the operand x, its output y
   and the seed init (#f when there is none; dinit is then #f)."
  (let* ((rank   (vector-length shape))
         (n      (vector-ref shape axis))
         (first  (if rev? (- n 1) 0))
         (dims   (vector->list shape))
         (along  (lambda (len) (list->vector (map (lambda (k d) (if (= k axis) len d)) (iota rank) dims))))
         (lshape (along 1))
         (ishape (list->vector (append (take dims axis) (drop dims (+ axis 1)))))
         (sl     (lambda (v s e)
                   (ops 'slice v (map (lambda (k) (if (= k axis) s 0)) (iota rank))
                        (map (lambda (k d) (if (= k axis) e d)) (iota rank) dims)
                        (along (- e s)))))
         (cat    (lambda (a b) (ops 'concat (list a b) shape)))
         (line   (lambda (v pos) (sl v pos (+ pos 1))))
         (lconst (lambda (val) (ops 'const val lshape)))
         ;; v at the next position in the scan's order, fill at the last
         (to-next (lambda (v fill)
                    (cond ((= n 1) fill)
                          (rev? (cat fill (sl v 0 (- n 1))))
                          (else (cat (sl v 1 n) fill)))))
         ;; v at the previous position, fill at the first
         (from-prev (lambda (v fill)
                      (cond ((= n 1) fill)
                            (rev? (cat (sl v 1 n) fill))
                            (else (cat fill (sl v 0 (- n 1)))))))
         ;; v with its first line replaced by fill
         (set-first (lambda (v fill)
                      (cond ((= n 1) fill)
                            (rev? (cat (sl v 0 (- n 1)) fill))
                            (else (cat fill (sl v 1 n))))))
         (gp     (if excl? (to-next g (lconst 0.0)) g))
         ;; the recurrence h_k = gp_k + c_k h_{k+1}, run against the scan
         (recur  (lambda (c expr) (ops 'scan gp shape expr #f (not rev?) #f (list c))))
         (to-init (lambda (v) (ops 'reshape v ishape))))
    (case op
      ((prod)
       (let* ((E  (ops 'scan x shape 'prod #t rev? init '()))
              (S  (recur (to-next x (lconst 1.0)) '(lambda (a b c) (+ b (* c a)))))
              (dx (ops 'mul E S shape))
              (di (and init (ops 'mul (line x first) (line S first) lshape))))
         (cons dx (and init (if excl? (ops 'add-init (to-init di) (to-init (line g first))) (to-init di))))))
      ((max min)
       (let* ((rel   (if (eq? op 'max) 'gt 'lt))
              (prev  (if excl? y (from-prev y (if init (ops 'reshape init lshape) (lconst 0.0)))))
              (raw   (if swapped?
                         (ops 'sub (ops 'const 1.0 shape) (ops 'mask rel prev x shape) shape)
                         (ops 'mask rel x prev shape)))
              (m     (if init raw (set-first raw (lconst 1.0))))
              (keep  (ops 'sub (ops 'const 1.0 shape) m shape))
              (T     (recur (to-next keep (lconst 0.0)) '(lambda (a b c) (if (> c 0.5) (+ b a) b))))
              (dx    (ops 'mul m T shape))
              (di    (and init (ops 'mul (line keep first) (line T first) lshape))))
         (cons dx (and init (if excl? (ops 'add-init (to-init di) (to-init (line g first))) (to-init di))))))
      (else (error "scan-gradient: no gradient rule for op" op)))))

;;;; ============================================================
;;;; Linear Algebra
;;;;
;;;; var-matmul backward uses lazy morphisms: morph-transpose produces
;;;; a zero-copy strided view, and morph-matmul on it creates a lazy
;;;; morphism-expr.  When realized, realize-morphism-expr routes the
;;;; strided operands through the gemm-strided path (execute-scheme-gemm),
;;;; which is stride-aware and handles non-row-major layouts correctly.
;;;; ============================================================

(define (var-matmul vA vB)
  "Gradient-tracking 2-D matrix multiply (M,K) x (K,N) -> (M,N).
   dA = g @ B^T   [lazy: morph-matmul g (morph-transpose B)]
   dB = A^T @ g   [lazy: morph-matmul (morph-transpose A) g]"
  (let* ((A   (var-value vA))
         (B   (var-value vB))
         (rg  (grad-requires? (list vA vB)))
         (out (make-var (morph-matmul A B) rg)))
    (when rg
      (morph-variable-parents-set! out
        (filter var-requires-grad? (list vA vB)))
      (morph-variable-grad-fn-set! out
        (lambda (g)
          (let ((A (var-value vA))
                (B (var-value vB)))
            (when (var-requires-grad? vA)
              (accumulate-grad! vA
                (morph-matmul g (morph-transpose B '(1 0)))))
            (when (var-requires-grad? vB)
              (accumulate-grad! vB
                (morph-matmul (morph-transpose A '(1 0)) g)))))))
    out))


;;;; ============================================================
;;;; Read-only accessors for integration modules
;;;;
;;;; These expose morph-variable fields needed by the nanograd
;;;; integration module without requiring raw define-record access.
;;;; ============================================================

(define (var-parents v) (morph-variable-parents v))
(define (var-grad-fn v)  (morph-variable-grad-fn v))


;;;; ============================================================
;;;; Backward Pass
;;;;
;;;; topo-sort uses DFS post-order with prepend, producing a list
;;;; where the root variable appears first and leaves appear last.
;;;; backward! processes the list in that order: root first (seed
;;;; already set), then each node calls its grad-fn to propagate
;;;; gradients to its parents.
;;;; ============================================================

(define (topo-sort root)
  "Return morph-variable nodes in root-first topological order.
   Uses DFS post-order with prepend: root first, leaves last.
   Each node appears exactly once (visited table prevents duplicates)."
  (let ((visited (make-hash-table)))
    (define (visit v order)
      (if (hash-table-ref/default visited (var-name v) #f)
          order
          (begin
            (hash-table-set! visited (var-name v) #t)
            (cons v (fold visit order (morph-variable-parents v))))))
    (visit root '())))

;;;; ============================================================
;;;; var-lift
;;;; ============================================================

(define (var-lift fn cell-ranks . vs)
  "Gradient-tracking frame lifting: a variable whose value is
   (morph-lift fn cell-ranks (var-value v) ...).

   fn maps cell morphisms to a morphism, as for morph-lift; weights it
   uses are taken from their variables with var-value.  The gradients of
   a lifted computation are derived from the morphism by ssa-vjp, which
   am-training-step/ssa uses.  backward! does not differentiate through
   it: the variable always requires grad, and its backward closure
   signals an error, so that a weight fn captures cannot silently miss
   its gradient."
  (let ((out (make-var (apply morph-lift fn cell-ranks (map var-value vs)) #t)))
    (morph-variable-parents-set! out (filter var-requires-grad? vs))
    (morph-variable-grad-fn-set!
     out
     (lambda (g)
       (error "var-lift: backward! cannot differentiate a lifted computation; train it with am-training-step/ssa (ssa-vjp)")))
    out))

(define (backward! var #!optional seed)
  "Run reverse-mode automatic differentiation from var.

   seed: optional upstream gradient morphism.  Defaults to
         morph-ones-like(var-value), which allocates a single
         concrete array of ones. This is the only allocation
         in a standard backward! call.

   After backward!, var-grad on each requires-grad leaf holds a
   lazy gradient morphism.  Call (realize (var-grad leaf)) to
   materialize it."
  (let ((g0 (or seed (morph-ones-like (var-value var)))))
    (accumulate-grad! var g0))
  (for-each
   (lambda (v)
     (let ((gfn (morph-variable-grad-fn v))
           (g   (morph-variable-grad v)))
       (when (and gfn g)
         (gfn g))))
   (topo-sort var)))

) ; end module array-morphisms-grad
