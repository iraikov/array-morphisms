;;; test-gather.scm
;;;
;;; Tests of indexing by data: morph-gather, morph-gather-along,
;;; morph-reduce-by-index and morph-reduce-by-index-along, their gradients
;;; (eager and ssa-vjp), their replay plans and their frame lifting.
;;;
;;; Organisation:
;;;   Group 1 - Construction: shapes, dtypes and errors
;;;   Group 2 - Eager realization against host references
;;;   Group 3 - Gradients
;;;   Group 4 - Replay plans
;;;   Group 5 - SSA functions with indices as arguments
;;;   Group 6 - Frame lifting

(import scheme (chicken base) (chicken format) (chicken condition)
        test
        (only srfi-1 every iota fold make-list take drop append-map list-tabulate)
        srfi-4
        datatype
        array-morphisms-core
        array-morphisms-basic-ops
        array-morphisms-structural-ops
        array-morphisms-realization
        array-morphisms-context
        array-morphisms-segop
        (prefix array-morphisms-grad am:)
        array-morphisms-ssa
        array-morphisms-lift
        array-morphisms-function)

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Helpers
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(define (ga-prod lst) (fold * 1 lst))

;; n values of dtype dt: smooth floats, or small integers.
(define (ga-vals n seed dt)
  (map (lambda (i)
         (if (memq dt '(s32 s64))
             (- (modulo (+ (* 7 i) (* 13 seed)) 11) 5)
             (* 1.3 (sin (+ (* 1.37 i) seed)))))
       (iota n)))

(define (ga-arr shape dt seed)
  (morph-from-list (ga-vals (ga-prod shape) seed dt) (list->vector shape) dt))

(define (ga-ids lst shape dt)
  (morph-from-list (if (memq dt '(f32 f64)) (map exact->inexact lst) lst) (list->vector shape) dt))

;; The elements of m in row-major order of its shape, whatever its layout.
(define (ga-elements m)
  (cases array-morphism (realize m)
    (concrete-array (data shape strides offset dtype _ _)
      (map (lambda (i)
             (typed-vector-ref data dtype
                               (multi-to-linear-index (linear-to-multi-index i shape) strides offset)))
           (iota (shape-size shape))))
    (else (error "ga-elements: not concrete"))))

(define (ga-same? xs ys)
  (and (= (length xs) (length ys))
       (every (lambda (x y)
                (if (and (flonum? x) (flonum? y) (nan? x) (nan? y)) #t (eqv? x y)))
              xs ys)))

(define (ga-same-all? xss yss)
  (and (= (length xss) (length yss)) (every ga-same? xss yss)))

(define (ga-close? xs ys #!optional (tol 1e-9))
  (and (= (length xs) (length ys))
       (every (lambda (x y) (<= (abs (- x y)) (* tol (max 1.0 (abs x) (abs y))))) xs ys)))

(define (ga-error? thunk)
  (condition-case (begin (thunk) #f) (e (exn) #t)))

;; The element of the row-major list vals of shape shape at index idx.
(define (ga-at vals shape idx)
  (list-ref vals (fold (lambda (i n acc) (+ (* acc n) i)) 0 idx shape)))

(define (ga-points shape)
  (map (lambda (i) (vector->list (linear-to-multi-index i (list->vector shape))))
       (iota (ga-prod shape))))

;; The host reference of a take-style gather: for each output point, the
;; source element whose index the reference computes from the definition.
(define (ga-ref-gather mv ms iv is axis bd #!key (mode 'error) (fill 0))
  (let* ((ri (length is))
         (out (append (take ms axis) (drop is bd) (drop ms (+ axis 1)))))
    (map (lambda (c)
           (let* ((pre  (take c axis))
                  (j    (take (drop c axis) (- ri bd)))
                  (post (drop c (+ axis (- ri bd))))
                  (k    (inexact->exact (ga-at iv is (append (take c bd) j)))))
             (if (and (<= 0 k) (< k (list-ref ms axis)))
                 (ga-at mv ms (append pre (list k) post))
                 (if (eq? mode 'fill) fill (error "ga-ref-gather: out of range" k)))))
         (ga-points out))))

;; The host reference of a take-along-axis gather.
(define (ga-ref-along mv ms iv is axis #!key (mode 'error) (fill 0))
  (map (lambda (c)
         (let ((k (inexact->exact (ga-at iv is c))))
           (if (and (<= 0 k) (< k (list-ref ms axis)))
               (ga-at mv ms (append (take c axis) (list k) (drop c (+ axis 1))))
               (if (eq? mode 'fill) fill (error "ga-ref-along: out of range" k)))))
       (ga-points is)))

;; The host reference of a reduction by index: the values, in row-major
;; order, combined with f into dest at the positions the gather reads.
;; round rounds each step to the dtype.
(define (ga-ref-reduce f dv ds iv is vv vs axis bd along? round #!key (mode 'error))
  (let ((acc (list->vector dv))
        (ri  (length is)))
    (for-each
     (lambda (c v)
       (let* ((k (inexact->exact (if along? (ga-at iv is c)
                                     (ga-at iv is (append (take c bd) (take (drop c axis) (- ri bd)))))))
              (pos (if along?
                       (append (take c axis) (list k) (drop c (+ axis 1)))
                       (append (take c axis) (list k) (drop c (+ axis (- ri bd)))))))
         (if (and (<= 0 k) (< k (list-ref ds axis)))
             (let ((p (fold (lambda (i n a) (+ (* a n) i)) 0 pos ds)))
               (vector-set! acc p (round (f (vector-ref acc p) v))))
             (unless (eq? mode 'skip) (error "ga-ref-reduce: out of range" k)))))
     (ga-points vs) vv)
    (vector->list acc)))

(define %ga-f32 (make-f32vector 1))
(define (ga-round-f32 x) (f32vector-set! %ga-f32 0 x) (f32vector-ref %ga-f32 0))
(define (ga-rounder dt)
  (case dt ((f32) ga-round-f32) ((f64) exact->inexact) (else (lambda (x) x))))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Group 1 - Construction
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(test-group "gather construction"
  (let ((m (ga-arr '(4 3 5) 'f32 1))
        (i2 (ga-ids '(0 1 2 3 0 1) '(2 3) 's32)))
    (test "axis 0, index rank 2" #(2 3 3 5) (morph-shape (morph-gather m i2)))
    (test "axis 1" #(4 2 3 5) (morph-shape (morph-gather m (ga-ids '(0 1 2 0 1 2) '(2 3) 's32) axis: 1)))
    (test "axis -1" #(4 3 2 3) (morph-shape (morph-gather m (ga-ids '(0 1 2 3 4 0) '(2 3) 's32) axis: -1)))
    (test "index rank 0 drops the axis" #(4 5)
      (morph-shape (morph-gather m (ga-ids '(1) '() 's32) axis: 1)))
    (test "batch-dims 1" #(4 6 5)
      (morph-shape (morph-gather m (ga-ids (make-list 24 0) '(4 6) 's32) axis: 1 batch-dims: 1)))
    (test "the dtype is the source's" 'f32 (morph-dtype (morph-gather m i2)))
    (test "gather-along has the shape of the indices" #(4 2 5)
      (morph-shape (morph-gather-along m (ga-ids (make-list 40 0) '(4 2 5) 's64) 1)))
    (test "reduce-by-index has dest's shape and dtype" '(#(4 3 5) f32)
      (let ((r (morph-reduce-by-index '+ m i2 (ga-arr '(2 3 3 5) 'f32 2))))
        (list (morph-shape r) (morph-dtype r))))
    (test-assert "every index dtype is accepted"
      (every (lambda (dt) (morphism-expr? (morph-gather m (ga-ids '(0 1) '(2) dt)))) '(s32 s64 f32 f64)))
    (test-assert "u32 indices are rejected"
      (ga-error? (lambda () (morph-gather m (ga-ids '(0 1) '(2) 'u32)))))
    (test-assert "axis out of range" (ga-error? (lambda () (morph-gather m i2 axis: 3))))
    (test-assert "an inexact axis" (ga-error? (lambda () (morph-gather m i2 axis: 1.0))))
    (test-assert "batch-dims above the axis"
      (ga-error? (lambda () (morph-gather m (ga-ids (make-list 4 0) '(4) 's32) axis: 0 batch-dims: 1))))
    (test-assert "batch-dims above the index rank"
      (ga-error? (lambda () (morph-gather m (ga-ids '(0) '() 's32) axis: 1 batch-dims: 1))))
    (test-assert "batch axes of different extents"
      (ga-error? (lambda () (morph-gather m (ga-ids (make-list 6 0) '(3 2) 's32) axis: 1 batch-dims: 1))))
    (test-assert "an unknown gather mode" (ga-error? (lambda () (morph-gather m i2 mode: 'skip))))
    (test-assert "a rank-0 source" (ga-error? (lambda () (morph-gather (ga-arr '() 'f64 1) i2))))
    (test-assert "a fractional fill for integer data"
      (ga-error? (lambda () (morph-gather (ga-arr '(4) 's32 1) i2 mode: 'fill fill: 0.5))))
    (test-assert "gather-along with indices of another rank"
      (ga-error? (lambda () (morph-gather-along m i2 0))))
    (test-assert "gather-along with another extent outside the axis"
      (ga-error? (lambda () (morph-gather-along m (ga-ids (make-list 30 0) '(4 2 4) 's32) 1))))
    (test-assert "reduce-by-index with values of the wrong shape"
      (ga-error? (lambda () (morph-reduce-by-index '+ m i2 (ga-arr '(2 3 3 4) 'f32 2)))))
    (test-assert "reduce-by-index with an unknown op"
      (ga-error? (lambda () (morph-reduce-by-index 'add m i2 (ga-arr '(2 3 3 5) 'f32 2)))))
    (test-assert "reduce-by-index with mode fill"
      (ga-error? (lambda () (morph-reduce-by-index '+ m i2 (ga-arr '(2 3 3 5) 'f32 2) mode: 'fill))))
    (test-assert "reduce-by-index with the blocked order"
      (ga-error? (lambda () (morph-reduce-by-index '+ m i2 (ga-arr '(2 3 3 5) 'f32 2) order: 'blocked))))))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Group 2 - Eager realization
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

;; (list result reference) for a gather of an array of shape ms by
;; indices (list, shape, dtype).
(define (ga-gather-case ms dt ilst is idt axis bd #!key (mode 'error) (fill 0) (seed 1))
  (let* ((m (ga-arr ms dt seed))
         (i (ga-ids ilst is idt)))
    (list (ga-elements (morph-gather m i axis: axis batch-dims: bd mode: mode fill: fill))
          (ga-ref-gather (ga-elements m) ms (ga-elements i) is
                         (if (< axis 0) (+ axis (length ms)) axis) bd mode: mode
                         fill: (if (memq dt '(f32 f64)) (exact->inexact fill) fill)))))

(define-syntax ga-check
  (syntax-rules ()
    ((_ name expr) (test-assert name (let ((r expr)) (ga-same? (car r) (cadr r)))))))

(test-group "gather realization"
  (for-each
   (lambda (dt)
     (ga-check (sprintf "~a axis 0, rank-1 indices, duplicates" dt)
               (ga-gather-case '(5 3) dt '(4 0 2 2 1) '(5) 's32 0 0))
     (ga-check (sprintf "~a middle axis, rank-2 indices" dt)
               (ga-gather-case '(2 4 3) dt '(3 0 1 1 2 3) '(2 3) 's64 1 0))
     (ga-check (sprintf "~a last axis" dt)
               (ga-gather-case '(2 3 4) dt '(3 2) '(2) 'f32 2 0))
     (ga-check (sprintf "~a rank-0 index" dt)
               (ga-gather-case '(4 3) dt '(2) '() 'f64 0 0))
     (ga-check (sprintf "~a batch-dims 1" dt)
               (ga-gather-case '(3 4 2) dt '(0 3 1 1 2 0) '(3 2) 's32 1 1))
     (ga-check (sprintf "~a batch-dims 2" dt)
               (ga-gather-case '(2 3 4) dt '(0 3 1 1 2 0 3 3 1 2 0 0) '(2 3 2) 's32 2 2)))
   '(f32 f64 s32))
  (ga-check "negative axis" (ga-gather-case '(2 3 4) 'f64 '(1 0) '(2) 's32 -1 0))
  (ga-check "mode fill" (ga-gather-case '(4 2) 'f64 '(1 -1 4 3) '(4) 's32 0 0 mode: 'fill fill: -9))
  (ga-check "mode fill with integer data" (ga-gather-case '(4 2) 's32 '(9 0) '(2) 's64 0 0 mode: 'fill fill: 7))
  (test-assert "mode error signals an index out of range"
    (ga-error? (lambda () (ga-elements (morph-gather (ga-arr '(4 2) 'f64 1) (ga-ids '(1 4) '(2) 's32))))))
  (test-assert "a negative index is out of range"
    (ga-error? (lambda () (ga-elements (morph-gather (ga-arr '(4 2) 'f64 1) (ga-ids '(-1) '(1) 's32))))))
  (test-assert "a fractional float index is an error"
    (ga-error? (lambda () (ga-elements (morph-gather (ga-arr '(4 2) 'f64 1) (ga-ids '(0.5) '(1) 'f64))))))
  (test "an index array of one element" '(6.0 7.0)
    (ga-elements (morph-gather (morph-from-list '(4.0 5.0 6.0 7.0) #(2 2) 'f64) (ga-ids '(1) '(1) 's32))))
  ;; Views: a transposed source, sliced indices.
  (let* ((m  (ga-arr '(3 5) 'f64 3))
         (mt (morph-transpose m '(1 0)))
         (ids (ga-ids '(0 1 2 3 4 0 4 2) '(8) 's32))
         (sl (morph-slice ids '(1) '(7) '(2))))
    (test-assert "a transposed source"
      (ga-same? (ga-elements (morph-gather mt (ga-ids '(4 0 2) '(3) 's32)))
                (ga-ref-gather (ga-elements mt) '(5 3) '(4 0 2) '(3) 0 0)))
    (test-assert "sliced indices"
      (ga-same? (ga-elements (morph-gather mt sl))
                (ga-ref-gather (ga-elements mt) '(5 3) (ga-elements sl) '(3) 0 0)))))

(test-group "gather-along realization"
  (for-each
   (lambda (axis)
     (let* ((ms '(3 4 2))
            (is (map (lambda (k d) (if (= k axis) 3 d)) (iota 3) ms))
            (m  (ga-arr ms 'f64 2))
            (iv (map (lambda (n) (modulo (* 7 n) (list-ref ms axis))) (iota (ga-prod is))))
            (i  (ga-ids iv is 's32)))
       (test-assert (sprintf "axis ~a" axis)
         (ga-same? (ga-elements (morph-gather-along m i axis))
                   (ga-ref-along (ga-elements m) ms iv is axis)))))
   '(0 1 2))
  (test "picking the target logit of each row" '(0.5 2.0)
    (ga-elements (morph-gather-along (morph-from-list '(0.1 0.5 0.2 2.0 0.3 0.4) #(2 3) 'f64)
                                     (ga-ids '(1 0) '(2 1) 'f32) -1)))
  (test "mode fill" '(0.1 -1.0)
    (ga-elements (morph-gather-along (morph-from-list '(0.1 0.5 0.2 2.0 0.3 0.4) #(2 3) 'f64)
                                     (ga-ids '(0 3) '(2 1) 's32) 1 mode: 'fill fill: -1))))

(define (ga-reduce-case op ds dt ilst is axis bd vdt #!key (mode 'error) (along? #f))
  (let* ((d (ga-arr ds dt 4))
         (i (ga-ids ilst is 's32))
         (vs (if along? is (append (take ds axis) (drop is bd) (drop ds (+ axis 1)))))
         (v (ga-arr vs vdt 5))
         (f (case op ((+) +) ((*) *) ((max) max) ((min) min))))
    (list (ga-elements (if along?
                           (morph-reduce-by-index-along op d i v axis mode: mode)
                           (morph-reduce-by-index op d i v axis: axis batch-dims: bd mode: mode)))
          (ga-ref-reduce f (ga-elements d) ds ilst is (ga-elements v) vs axis bd along?
                         (ga-rounder dt) mode: mode))))

(test-group "reduce-by-index realization"
  (for-each
   (lambda (op)
     (for-each
      (lambda (dt)
        (ga-check (sprintf "~a ~a axis 0 with duplicates" op dt)
                  (ga-reduce-case op '(4 3) dt '(1 3 1 0 1) '(5) 0 0 dt))
        (ga-check (sprintf "~a ~a middle axis, rank-2 indices" op dt)
                  (ga-reduce-case op '(2 4 3) dt '(3 0 3 1 3 2) '(2 3) 1 0 dt))
        (ga-check (sprintf "~a ~a batch-dims 1" op dt)
                  (ga-reduce-case op '(3 4 2) dt '(0 3 0 1 2 2) '(3 2) 1 1 dt))
        (ga-check (sprintf "~a ~a along axis 1" op dt)
                  (ga-reduce-case op '(3 4) dt '(0 0 3 1 2 2) '(3 2) 1 0 dt along?: #t)))
      '(f32 f64 s32)))
   '(+ * max min))
  (ga-check "mode skip drops indices out of range"
            (ga-reduce-case '+ '(4 3) 'f64 '(1 4 -1 0 1) '(5) 0 0 'f64 mode: 'skip))
  (test-assert "mode error signals an index out of range"
    (ga-error? (lambda () (ga-elements (morph-reduce-by-index '+ (ga-arr '(4 2) 'f64 1) (ga-ids '(4) '(1) 's32)
                                                               (ga-arr '(1 2) 'f64 2))))))
  (ga-check "f64 values into an f32 destination round every step"
            (ga-reduce-case '+ '(2 2) 'f32 '(0 0 0 1 0) '(5) 0 0 'f64))
  (test "f32 accumulation rounds after every step" '(16777216.0)
    (ga-elements (morph-reduce-by-index '+ (morph-from-list '(16777216.0) #(1) 'f32)
                                        (ga-ids '(0 0 0) '(3) 's32)
                                        (morph-from-list '(1.0 1.0 1.0) #(3) 'f32))))
  (test "values whose indices are all out of range leave dest in mode skip" '(1.0 2.0)
    (ga-elements (morph-reduce-by-index '+ (morph-from-list '(1.0 2.0) #(2) 'f64)
                                        (ga-ids '(2 -1) '(2) 's32) (morph-from-list '(5.0 6.0) #(2) 'f64)
                                        mode: 'skip)))
  (test "a transposed dest" '(11.0 3.0 2.0 4.0 3.0 5.0)
    (ga-elements (morph-reduce-by-index '+ (morph-transpose (morph-from-list '(1.0 2.0 3.0 3.0 4.0 5.0) #(2 3) 'f64) '(1 0))
                                        (ga-ids '(0) '(1) 's32) (morph-from-list '(10.0 0.0) #(1 2) 'f64)))))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Group 3 - Gradients
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

;; The gradients of the scalar loss (build vars) with respect to the
;; parameters params (arrays), from ssa-vjp, as (traced replayed) lists.
(define (ga-ssa-grads build params #!optional (policy #t))
  (parameterize ((segop-fusion policy))
    (let* ((vars  (map (lambda (p) (am:make-var p #t)) params))
           (loss  (build vars))
           (fwd   (morphism-to-ssa loss))
           (joint (ssa-vjp fwd (map (lambda (p) (ssa-constant-id fwd p)) params) (ssa-loss-binding-val fwd)))
           (ctx   (make-morphism-context))
           (run   (lambda ()
                    (let ((res (ssa-realize/ctx ctx joint)))
                      (unless (eq? (context-mode ctx) 'replay) (finalize-context! ctx))
                      (reset-context! ctx)
                      (map ga-elements res))))
           (traced (run)))
      (list traced (run) joint))))

(define (ga-eager-grads build params)
  (let* ((vars (map (lambda (p) (am:make-var p #t)) params))
         (loss (build vars)))
    (am:backward! loss)
    (cons (ga-elements (am:var-value loss)) (map (lambda (v) (ga-elements (am:var-grad v))) vars))))

;; Central differences of the scalar loss (build vars) with respect to
;; parameter k of params (f64 arrays).
(define (ga-finite-diff build params k #!optional (eps 1e-6))
  (let* ((p (list-ref params k))
         (vals (ga-elements p))
         (shape (morph-shape p))
         (loss-at (lambda (vs)
                    (car (ga-elements
                          (am:var-value
                           (build (map (lambda (q j)
                                         (am:make-var (if (= j k) (morph-from-list vs shape 'f64) q) #f))
                                       params (iota (length params))))))))))
    (map (lambda (i)
           (let ((with (lambda (d) (loss-at (map (lambda (v j) (if (= i j) (+ v d) v)) vals (iota (length vals)))))))
             (/ (- (with eps) (with (- eps))) (* 2 eps))))
         (iota (length vals)))))

(define ga-C (ga-arr '(5 3) 'f64 9))
(define ga-ids1 (ga-ids '(4 0 2 2 1) '(5) 's32))

(define (ga-embed-loss vars)
  (am:var-sum (am:var* (am:var-gather (car vars) ga-ids1) (am:make-var ga-C #f))))

(test-group "gradients"
  (let* ((T (ga-arr '(6 3) 'f64 1))
         (eager (ga-eager-grads ga-embed-loss (list T)))
         (ssa (ga-ssa-grads ga-embed-loss (list T)))
         ;; The one-hot product: onehot^T C.
         (onehot (append-map (lambda (id) (map (lambda (v) (if (= v id) 1.0 0.0)) (iota 6))) '(4 0 2 2 1)))
         (xtg (append-map (lambda (v)
                            (map (lambda (j)
                                   (fold + 0.0 (map (lambda (n) (* (list-ref onehot (+ (* n 6) v))
                                                                   (ga-at (ga-elements ga-C) '(5 3) (list n j))))
                                                    (iota 5))))
                                 (iota 3)))
                          (iota 6))))
    (test-assert "the embedding gradient equals the one-hot product's" (ga-close? (cadr eager) xtg))
    (test-assert "the gradient matches finite differences"
      (ga-close? (cadr eager) (ga-finite-diff ga-embed-loss (list T) 0) 1e-6))
    (test-assert "ssa-vjp agrees with backward!" (ga-close? (cadr (car ssa)) (cadr eager)))
    (test-assert "the replay equals the trace bit for bit" (ga-same? (cadr (car ssa)) (cadr (cadr ssa))))
    (test-assert "the loss replays" (ga-same? (car (car ssa)) (car eager))))
  ;; gather with mode fill: the filled positions get no gradient.
  (let* ((T (ga-arr '(3 2) 'f64 2))
         (build (lambda (vars)
                  (am:var-sum (am:var* (am:var-gather (car vars) (ga-ids '(2 5 0 2) '(4) 's32) mode: 'fill fill: 3)
                                       (am:make-var (ga-arr '(4 2) 'f64 3) #f)))))
         (eager (ga-eager-grads build (list T))))
    (test-assert "mode fill: finite differences"
      (ga-close? (cadr eager) (ga-finite-diff build (list T) 0) 1e-6))
    (test-assert "mode fill: ssa-vjp agrees" (ga-close? (cadr (car (ga-ssa-grads build (list T)))) (cadr eager))))
  ;; gather-along along axis 1 with batch rows.
  (let* ((X (ga-arr '(3 4) 'f64 4))
         (build (lambda (vars)
                  (am:var-sum (am:var* (am:var-gather-along (car vars) (ga-ids '(1 3 0 0 2 2) '(3 2) 'f32) 1)
                                       (am:make-var (ga-arr '(3 2) 'f64 5) #f)))))
         (eager (ga-eager-grads build (list X))))
    (test-assert "gather-along: finite differences"
      (ga-close? (cadr eager) (ga-finite-diff build (list X) 0) 1e-6))
    (test-assert "gather-along: ssa-vjp agrees" (ga-close? (cadr (car (ga-ssa-grads build (list X)))) (cadr eager))))
  ;; reduce-by-index +: both dest and values are parameters.
  (for-each
   (lambda (along?)
     (let* ((D (ga-arr '(4 3) 'f64 6))
            (V (ga-arr (if along? '(4 2) '(5 3)) 'f64 7))
            (ids (if along? (ga-ids '(0 2 1 1 2 0 0 0) '(4 2) 's32) (ga-ids '(1 3 4 1 0) '(5) 's32)))
            (W (ga-arr '(4 3) 'f64 8))
            (build (lambda (vars)
                     (am:var-sum (am:var* (if along?
                                              (am:var-reduce-by-index-along '+ (car vars) ids (cadr vars) 1)
                                              (am:var-reduce-by-index '+ (car vars) ids (cadr vars) mode: 'skip))
                                          (am:make-var W #f)))))
            (eager (ga-eager-grads build (list D V)))
            (ssa (ga-ssa-grads build (list D V)))
            (name (if along? "reduce-by-index-along" "reduce-by-index")))
       (test-assert (string-append name ": d dest matches finite differences")
         (ga-close? (cadr eager) (ga-finite-diff build (list D V) 0) 1e-6))
       (test-assert (string-append name ": d values match finite differences")
         (ga-close? (caddr eager) (ga-finite-diff build (list D V) 1) 1e-6))
       (test-assert (string-append name ": ssa-vjp agrees")
         (and (ga-close? (cadr (car ssa)) (cadr eager)) (ga-close? (caddr (car ssa)) (caddr eager))))
       (test-assert (string-append name ": the replay equals the trace")
         (ga-same-all? (car ssa) (cadr ssa)))))
   '(#f #t))
  (test-assert "reduce-by-index with max has no gradient (eager)"
    (ga-error? (lambda () (am:var-reduce-by-index 'max (am:make-var (ga-arr '(2) 'f64 1) #t)
                                                  (ga-ids '(0) '(1) 's32) (am:make-var (ga-arr '(1) 'f64 2) #f)))))
  (test-assert "reduce-by-index with max has no gradient (ssa-vjp)"
    (ga-error? (lambda ()
                 (ga-ssa-grads (lambda (vars)
                                 (am:var-sum (am:make-var (morph-reduce-by-index 'max (am:var-value (car vars))
                                                                                 (ga-ids '(0) '(1) 's32)
                                                                                 (ga-arr '(1) 'f64 2))
                                                          #t)))
                               (list (ga-arr '(2) 'f64 1))))))
  (test-assert "max with operands that need no gradient is allowed"
    (am:morph-variable? (am:var-reduce-by-index 'max (am:make-var (ga-arr '(2) 'f64 1) #f)
                                             (ga-ids '(0) '(1) 's32) (am:make-var (ga-arr '(1) 'f64 2) #f))))
  (test "indices given as a variable get no gradient" #f
    (let* ((ids (am:make-var (ga-ids '(1 0) '(2) 'f64) #f))
           (T (am:make-var (ga-arr '(2 2) 'f64 1) #t))
           (loss (am:var-sum (am:var-gather T ids))))
      (am:backward! loss)
      (am:var-grad ids))))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Group 4 - Replay plans
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(define (ga-tags prog)
  (map car (cdr (assq 'counts (replay-plan-stats prog)))))

;; Runs the program of the morphism graph out (a list of morphisms) twice;
;; returns (traced replayed prog).
(define (ga-replay outs #!optional (policy #t))
  (parameterize ((segop-fusion policy))
    (let* ((prog (morphism-to-ssa (map (lambda (m) (am:make-var m #f)) outs)))
           (ctx  (make-morphism-context))
           (run  (lambda ()
                   (let ((res (ssa-realize/ctx ctx prog)))
                     (unless (eq? (context-mode ctx) 'replay) (finalize-context! ctx))
                     (reset-context! ctx)
                     (map ga-elements res))))
           (traced (run)))
      (list traced (run) prog))))

;; A backend that runs every segop in the reference interpreter.
(define ga-interpreter-backend
  (make-segop-backend
   'ga-interpreter
   (lambda (sg)
     (let ((refs (map segop-operand-slot (segop-inputs sg))))
       (cons 'segop/interpreted
             (lambda (deref buf #!optional (extra '()))
               (segop-interpret sg (map (lambda (r)
                                          (cases array-morphism (deref r)
                                            (concrete-array (data _ _ _ _ _ _) data)
                                            (else (error "not concrete"))))
                                        refs)
                                (cons buf extra))))))))

(test-group "replay plans"
  (let* ((T   (ga-arr '(6 4) 'f32 1))
         (ids (ga-ids '(5 0 3 3 1 0) '(2 3) 's32))
         (D   (ga-arr '(6 4) 'f32 2))
         (V   (ga-arr '(2 3 4) 'f32 3))
         (outs (list (morph-gather T ids) (morph-reduce-by-index '+ D ids V)))
         (eager (map ga-elements outs))
         (r (ga-replay outs)))
    (test-assert "the row kernels are chosen"
      (and (memq 'segop/gather-rows (ga-tags (caddr r))) (memq 'segop/reduce-by-index-rows (ga-tags (caddr r)))))
    (test-assert "the trace equals eager realization" (ga-same-all? (car r) eager))
    (test-assert "the replay equals the trace bit for bit" (ga-same-all? (car r) (cadr r)))
    (test-assert "the interpreter gives the same values"
      (ga-same-all? (car (parameterize ((segop-backends (list ga-interpreter-backend))) (ga-replay outs))) eager)))
  ;; Layouts the row kernels do not take: the strided loops.
  (let* ((T   (morph-transpose (ga-arr '(4 6) 'f64 1) '(1 0)))
         (ids (morph-transpose (ga-ids '(5 0 3 3 1 0) '(3 2) 's64) '(1 0)))
         (outs (list (morph-gather T ids)
                     (morph-gather (ga-arr '(3 5 2) 'f64 4) (ga-ids '(4 4 0) '(3) 'f32) axis: 1)
                     (morph-gather (ga-arr '(3 4) 'f64 5) (ga-ids '(0 3 9) '(3) 's32) axis: 1 mode: 'fill fill: 2)
                     (morph-gather-along (ga-arr '(3 4) 'f64 6) (ga-ids '(1 0 3) '(3 1) 's32) 1)
                     (morph-reduce-by-index 'max (ga-arr '(3 4) 'f64 7) (ga-ids '(2 0 2) '(3) 's32)
                                            (ga-arr '(3 3) 'f64 8) axis: 1)
                     (morph-reduce-by-index '+ (ga-arr '(5 2) 's32 9) (ga-ids '(4 4 9) '(3) 's32)
                                            (ga-arr '(3 2) 's32 10) mode: 'skip)))
         (eager (map ga-elements outs))
         (r (ga-replay outs))
         (stats (replay-plan-stats (caddr r))))
    (test-assert "the strided gather and reduction are chosen"
      (and (memq 'segop/gather (ga-tags (caddr r))) (memq 'segop/reduce-by-index (ga-tags (caddr r)))))
    (test-assert "replay-plan-stats lists their shapes" (pair? (cdr (assq 'ri-index-shapes stats))))
    (test-assert "the trace equals eager realization" (ga-same-all? (car r) eager))
    (test-assert "the replay equals the trace bit for bit" (ga-same-all? (car r) (cadr r)))
    (test-assert "the interpreter gives the same values"
      (ga-same-all? (car (parameterize ((segop-backends (list ga-interpreter-backend))) (ga-replay outs))) eager)))
  ;; Indices computed by another binding of the program, read at run time.
  (let* ((T (ga-arr '(5 3) 'f64 1))
         (f (morph-from-list '(0.1 1.6 0.6 2.3) #(4) 'f64))
         (ids (morph-cast (morph+ f f) 's32))
         (r (ga-replay (list (morph-gather T ids)))))
    (test-assert "indices from another binding"
      (and (ga-same-all? (car r) (list (ga-ref-gather (ga-elements T) '(5 3) '(0 3 1 4) '(4) 0 0)))
           (ga-same-all? (car r) (cadr r)))))
  ;; Fusion policies: identical results, and the gathers stay unfused.
  (let* ((T (ga-arr '(5 3) 'f64 1))
         (outs (list (morph* (morph-exp (morph-gather (morph+ T T) ga-ids1)) (ga-arr '(5 3) 'f64 2)))))
    (test-assert "every fusion policy gives the same values and keeps the gather"
      (let ((base (car (ga-replay outs #f))))
        (every (lambda (p)
                 (let ((r (ga-replay outs p)))
                   (and (ga-same-all? (car r) base) (ga-same-all? (cadr r) base)
                        (memq 'segop/gather-rows (ga-tags (caddr r))))))
               '(#f #t all)))))
  (test-assert "a reduction that skips every value replays"
    (let ((r (ga-replay (list (morph-reduce-by-index '+ (ga-arr '(3 2) 'f64 1) (ga-ids '(3 -2) '(2) 's32)
                                                     (ga-arr '(2 2) 'f64 2) mode: 'skip)))))
      (ga-same-all? (car r) (list (ga-elements (ga-arr '(3 2) 'f64 1))))))
  (test-assert "an index out of range in replay is an error"
    (let* ((ids (make-s32vector 2 0))
           (I   (make-morphism ids '(2) 's32))
           (prog (morphism-to-ssa (list (am:make-var (morph-gather (ga-arr '(3 2) 'f64 1) I) #f))))
           (ctx (make-morphism-context)))
      (ssa-realize/ctx ctx prog)
      (finalize-context! ctx)
      (reset-context! ctx)
      (s32vector-set! ids 1 3)
      (ga-error? (lambda () (ssa-realize/ctx ctx prog))))))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Group 5 - SSA functions
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

(define (ga-fn-build args)
  (let ((g (am:var-gather (cdr (assq 'T args)) (cdr (assq 'ids args)))))
    `((loss . ,(am:var-sum (am:var* g (cdr (assq 'C args))))) (g . ,g))))

(test-group "SSA functions with indices as arguments"
  (let* ((f (make-ssa-function ga-fn-build wrt: '(T) scalar-output: 'loss))
         (T (ga-arr '(6 3) 'f64 1))
         (check (lambda (ilst idt)
                  (let ((ids (ga-ids ilst '(5) idt)))
                    (let-values (((o g) (ssa-function-call f `((T . ,T) (ids . ,ids) (C . ,ga-C)))))
                      (let* ((build (lambda (vars)
                                      (am:var-sum (am:var* (am:var-gather (car vars) ids) (am:make-var ga-C #f)))))
                             (eager (ga-eager-grads build (list T))))
                        (and (ga-same? (ga-elements (cdr (assq 'g o)))
                                       (ga-ref-gather (ga-elements T) '(6 3) ilst '(5) 0 0))
                             (ga-close? (ga-elements (cdr (assq 'T g))) (cadr eager)))))))))
    (test-assert "outputs and gradients follow the indices of each call"
      (and (check '(4 0 2 2 1) 's32) (check '(5 5 5 0 1) 's32) (check '(0 1 2 3 4) 's32)))
    (test "one specialization for s32 indices" 1 (length (ssa-function-specializations f)))
    (test-assert "float indices get their own specialization"
      (and (check '(1 1 3 0 2) 'f32) (check '(2 4 0 0 5) 'f32)
           (= 2 (length (ssa-function-specializations f)))))
    (test-assert "no gradient for the indices" (check '(3 2 1 0 5) 's32))))

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;;; Group 6 - Frame lifting
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

;; The cells of argument a with frame rank fr, each copied into an array.
(define (ga-cells a fr)
  (let* ((shape (vector->list (get-morphism-shape a)))
         (cell  (drop shape fr))
         (size  (ga-prod cell))
         (vals  (ga-elements a)))
    (map (lambda (c) (morph-from-list (take (drop vals (* c size)) size) (list->vector cell)
                                      (get-morphism-dtype a)))
         (iota (ga-prod (take shape fr))))))

;; True when (morph-lift fn ranks args...) equals fn on every cell, where
;; frs gives the frame rank of each argument (0 for a shared argument).
(define (ga-lift-ok? fn ranks frs . args)
  (let* ((n (fold max 1 (map (lambda (a fr) (ga-prod (take (vector->list (get-morphism-shape a)) fr)))
                             args frs)))
         (cells (map (lambda (a fr) (if (= fr 0) #f (ga-cells a fr))) args frs))
         (oracle (append-map (lambda (c)
                               (ga-elements (apply fn (map (lambda (cs a) (if cs (list-ref cs c) a))
                                                           cells args))))
                             (iota n))))
    (ga-same? (ga-elements (apply morph-lift fn ranks args)) oracle)))

(test-group "frame lifting"
  (let ((T  (ga-arr '(5 3) 'f64 1))
        (TF (ga-arr '(2 5 3) 'f64 2))
        (IF (ga-ids '(4 0 2 1 1 3) '(2 3) 's32))
        (I  (ga-ids '(4 0 2) '(3) 's32)))
    (test-assert "framed indices into a shared table"
      (ga-lift-ok? (lambda (t i) (morph-gather t i)) '(2 1) '(0 1) T IF))
    (test-assert "a framed table with shared indices"
      (ga-lift-ok? (lambda (t i) (morph-gather t i)) '(2 1) '(1 0) TF I))
    (test-assert "both framed"
      (ga-lift-ok? (lambda (t i) (morph-gather t i)) '(2 1) '(1 1) TF IF))
    (test-assert "framed indices, gather along axis 1"
      (ga-lift-ok? (lambda (t i) (morph-gather t i axis: 1 mode: 'fill fill: 0))
                   '(2 1) '(0 1) T (ga-ids '(2 0 1 1 0 2) '(2 3) 's32)))
    (test-assert "gather-along with framed indices"
      (ga-lift-ok? (lambda (t i) (morph-gather-along t i 1)) '(2 2) '(0 1)
                   T (ga-ids '(0 2 1 2 0 0 1 1 1 0 2 2 2 0 1 0 0 0 1 2) '(2 5 2) 's32)))
    (test-assert "reduce-by-index with framed values and shared indices"
      (ga-lift-ok? (lambda (d v) (morph-reduce-by-index '+ d I v)) '(2 2) '(0 1)
                   T (ga-arr '(2 3 3) 'f64 3)))
    (test-assert "reduce-by-index with everything framed"
      (ga-lift-ok? (lambda (d i v) (morph-reduce-by-index '+ d i v)) '(2 1 2) '(1 1 1)
                   TF IF (ga-arr '(2 3 3) 'f64 4)))
    (test-assert "reduce-by-index-along with framed indices and values"
      (ga-lift-ok? (lambda (d i v) (morph-reduce-by-index-along 'max d i v 0)) '(2 2 2) '(0 1 1)
                   T (ga-ids '(4 0 2 1 1 3 0 0 0 1 2 3) '(2 2 3) 's32) (ga-arr '(2 2 3) 'f64 5)))))

(test-exit)
