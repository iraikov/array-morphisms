;;; Basic Morphisms
;;
;;; Implements arithmetic, transcendental, and comparison morphisms
;;; with broadcasting, type promotion, and compute-index-fn generation


(module array-morphisms-basic-ops
        
        (;; Binary arithmetic
         morph+ morph- morph* morph/ morph-pow
                ;; Unary transcendental
                morph-sqrt morph-exp morph-log morph-sin morph-cos morph-tan
                ;; Unary arithmetic
                morph-negate morph-abs morph-floor morph-ceiling
                ;; Activation functions
                morph-relu morph-sigmoid morph-tanh-am
                ;; Dtype conversion
                morph-cast cast-combiner
                ;; Comparisons
                morph> morph< morph= morph>= morph<=
                ;; Selection, and the minimum, maximum and clamp built on it
                morph-where morph-max morph-min morph-clamp where-body
                ;; Higher-order
                morph-map morph-reduce
                ;; Scans
                morph-scan morph-cumsum morph-cumprod
                ;; Indexing by data (gather-ops.scm)
                morph-gather morph-gather-along
                morph-reduce-by-index morph-reduce-by-index-along
                ;; Helpers
                create-binary-morphism
                create-unary-morphism
                create-comparison-morphism
                infer-binary-batch-axis
                infer-unary-dtype
                get-reduction-function)

        
        (import scheme (chicken base)
                srfi-4 datatype matchable
                srfi-1 srfi-69 array-morphisms-core
                array-morphisms-index-fn array-morphisms-scalar-ops
                (only array-morphisms-segop combine-expression? combine-expression-arity))

;;; ============================================================================
;;; Helper Functions for Binary Operations
;;; ============================================================================

        
(define (create-binary-morphism operation m1 m2)
  "Create binary morphism with broadcasting and type promotion
   
   Args:
     operation: Symbol naming the operation (add, sub, mul, div, pow)
     m1, m2: Morphisms to combine
   
   Returns:
     morphism-expr with compute-index-fn"
  
  ;; Validate inputs are morphisms
  (unless (array-morphism? m1)
    (error "First operand must be an array morphism" m1))
  (unless (array-morphism? m2)
    (error "Second operand must be an array morphism" m2))
  
  (let* ((shape1 (get-morphism-shape m1))
         (shape2 (get-morphism-shape m2))
         (dtype1 (get-morphism-dtype m1))
         (dtype2 (get-morphism-dtype m2))
         
         ;; Compute result shape and dtype
         (result-shape (broadcast-shapes shape1 shape2))
         (result-dtype (promote-types dtype1 dtype2))
         
         ;; Get combiner function for operation
         (combiner (get-binary-combiner operation))
         
         ;; Create compute-index-fn
         (index-fn (make-binary-compute-index-fn 
                    shape1 shape2 result-shape combiner))
         
         ;; Determine batch axis (if both batched, must match)
         (batch-axis (infer-binary-batch-axis m1 m2)))
    
    (morphism-expr (gensym 'morph-)
                   operation
                   (list m1 m2)
                   index-fn
                   result-shape
                   result-dtype
                   '()
                   batch-axis)))

(define (make-binary-compute-index-fn shape1 shape2 result-shape combiner)
  "Create compute-index-fn for binary operation with broadcasting
   
   Args:
     shape1, shape2: Input shapes
     result-shape: Broadcasted result shape
     combiner: Binary function to apply
   
   Returns:
     compute-index-fn record"
  
  (let ((rank1 (vector-length shape1))
        (rank2 (vector-length shape2))
        (result-rank (vector-length result-shape)))
    
    ;; Create index functions for broadcasting
    (define (broadcast-index-fn shape)
      (lambda (result-idx)
        (let* ((result-rank (length result-idx))
               (shape-rank (vector-length shape))
               (rank-diff (- result-rank shape-rank)))
          
          ;; Drop leading dimensions if result has more dimensions
          (let ((offset-idx (if (> rank-diff 0)
                               (drop result-idx rank-diff)
                               result-idx)))
            
            ;; Broadcast: if dimension is 1, use 0; otherwise use index
            (map (lambda (idx dim)
                   (if (= dim 1) 0 idx))
                 offset-idx
                 (vector->list shape))))))
    
    (let ((idx-fn-1 (broadcast-index-fn shape1))
          (idx-fn-2 (broadcast-index-fn shape2)))
      
      (make-compute-index-fn 
       (list idx-fn-1 idx-fn-2)
       combiner
       (list shape1 shape2)))))

(define (get-binary-combiner operation)
  "Return the combiner of a binary operation (add, sub, mul, div or pow),
   taken from the scalar-op table."
  (case operation
    ((add sub mul div pow) (scalar-op-combiner operation))
    (else (error "Unknown binary operation" operation))))

(define (infer-binary-batch-axis m1 m2)
  "Infer batch axis for binary operation
   
   Rules:
   - If both not batched: result not batched (-1)
   - If one batched, one not: result batched (inherit batch axis)
   - If both batched with same axis: result batched (same axis)
   - If both batched with different axes: error"
  
  (let ((batch1 (get-morphism-batch-axis m1))
        (batch2 (get-morphism-batch-axis m2)))
    
    (cond
      ;; Both not batched
      ((and (= batch1 -1) (= batch2 -1)) -1)
      
      ;; m1 batched, m2 not
      ((and (>= batch1 0) (= batch2 -1)) batch1)
      
      ;; m1 not, m2 batched
      ((and (= batch1 -1) (>= batch2 0)) batch2)
      
      ;; Both batched, same axis
      ((and (>= batch1 0) (>= batch2 0) (= batch1 batch2)) batch1)
      
      ;; Both batched, different axes
      (else (error "Cannot combine morphisms with different batch axes"
                   batch1 batch2)))))

;;; ============================================================================
;;; Binary Arithmetic Morphisms
;;; ============================================================================

(define (morph+ m1 m2)
  "Element-wise addition with broadcasting
   
   Example:
     (morph+ (morph-from-list '(1 2 3)) 
             (morph-from-list '(10)))"
  (create-binary-morphism 'add m1 m2))

(define (morph- m1 m2)
  "Element-wise subtraction with broadcasting"
  (create-binary-morphism 'sub m1 m2))

(define (morph* m1 m2)
  "Element-wise multiplication with broadcasting"
  (create-binary-morphism 'mul m1 m2))

(define (morph/ m1 m2)
  "Element-wise division with broadcasting
   
   Note: No automatic check for division by zero
         User should validate inputs"
  (create-binary-morphism 'div m1 m2))

(define (morph-pow m1 m2)
  "Element-wise exponentiation with broadcasting
   
   Example:
     (morph-pow base-morph exponent-morph)"
  (create-binary-morphism 'pow m1 m2))

;;; ============================================================================
;;; Helper Functions for Unary Operations
;;; ============================================================================

(define (floating-point-type? dtype)
  (case dtype
    ((f64 f32) #t)
    (else #f)))

(define (create-unary-morphism operation m)
  "Create unary morphism
   
   Args:
     operation: Symbol naming the operation (sqrt, exp, log, etc.)
     m: Morphism to transform
   
   Returns:
     morphism-expr with compute-index-fn"
  
  (unless (array-morphism? m)
    (error "Operand must be an array morphism" m))
  
  (let* ((shape (get-morphism-shape m))
         (dtype (get-morphism-dtype m))
         
         ;; Some operations promote to float
         (result-dtype (infer-unary-dtype operation dtype))
         
         ;; Get transformer function
         (transformer (get-unary-transformer operation))
         
         ;; Create compute-index-fn
         (index-fn (make-unary-compute-index-fn transformer))
         
         ;; Preserve batch axis
         (batch-axis (get-morphism-batch-axis m)))
    
    (morphism-expr (gensym 'morph-)
                   operation
                   (list m)
                   index-fn
                   shape
                   result-dtype
                   '()
                   batch-axis)))

(define (make-unary-compute-index-fn transformer)
  "Create compute-index-fn for unary operation
   
   Args:
     transformer: Unary function to apply
   
   Returns:
     compute-index-fn record"
  
  ;; The transformer itself is the combiner, so that replay can
  ;; recognize the plain ops (for example exp) by identity.
  (make-compute-index-fn 
   (list (lambda (idx) idx))  ; Identity index function
   transformer
   '()))

(define (get-unary-transformer operation)
  "Return the transformer of a unary operation, taken from the scalar-op
   table.  The arithmetic and transcendental ops use the standard Scheme
   procedures (sqrt, exp, -, abs, ...), so that integer dtypes are kept
   and the plain ops can be recognized by identity; the activations
   (relu, sigmoid, tanh) convert their argument to a flonum first."
  (case operation
    ((sqrt exp log sin cos tan negate abs floor ceiling relu sigmoid tanh)
     (scalar-op-combiner operation))
    (else (error "Unknown unary operation" operation))))

(define (infer-unary-dtype operation dtype)
  "Infer result dtype for unary operation
   
   Transcendental functions promote integers to f64"
  
  (case operation
    ;; Transcendental always returns float
    ((sqrt exp log sin cos tan relu sigmoid tanh)
     (if (floating-point-type? dtype)
         dtype
         'f64))
    
    ;; Arithmetic preserves type
    ((negate abs floor ceiling)
     dtype)
    
    (else dtype)))

;;; ============================================================================
;;; Unary Transcendental Morphisms
;;; ============================================================================

(define (morph-sqrt m)
  "Element-wise square root
   
   Promotes integers to f64"
  (create-unary-morphism 'sqrt m))

(define (morph-exp m)
  "Element-wise exponential (e^x)
   
   Promotes integers to f64"
  (create-unary-morphism 'exp m))

(define (morph-log m)
  "Element-wise natural logarithm
   
   Promotes integers to f64
   Note: No automatic check for log of negative numbers"
  (create-unary-morphism 'log m))

(define (morph-sin m)
  "Element-wise sine
   
   Promotes integers to f64"
  (create-unary-morphism 'sin m))

(define (morph-cos m)
  "Element-wise cosine
   
   Promotes integers to f64"
  (create-unary-morphism 'cos m))

(define (morph-tan m)
  "Element-wise tangent
   
   Promotes integers to f64"
  (create-unary-morphism 'tan m))

;;; ============================================================================
;;; Unary Arithmetic Morphisms
;;; ============================================================================

(define (morph-negate m)
  "Element-wise negation
   
   Preserves dtype"
  (create-unary-morphism 'negate m))

(define (morph-abs m)
  "Element-wise absolute value
   
   Preserves dtype"
  (create-unary-morphism 'abs m))

(define (morph-floor m)
  "Element-wise floor
   
   Preserves dtype"
  (create-unary-morphism 'floor m))

(define (morph-ceiling m)
  "Element-wise ceiling

   Preserves dtype"
  (create-unary-morphism 'ceiling m))

;;; ============================================================================
;;; Dtype Conversion
;;; ============================================================================

(define (cast-identity x) x)

(define (cast-combiner dtype)
  "The combiner of a cast to dtype.  A cast to f32 or f64 converts its
   argument with exact->inexact; a cast to an integer dtype passes the
   value on, and storing it truncates.  Every call for the same dtype class
   returns the same procedure."
  (if (floating-point-type? dtype) exact->inexact cast-identity))

(define (morph-cast m dtype)
  "Element-wise conversion of m to dtype.  Converting to f32 rounds to
   single precision when the result is stored; converting to an integer
   dtype truncates.  The result has op name cast and metadata
   ((dtype . dtype))."
  (unless (array-morphism? m)
    (error "Operand must be an array morphism" m))
  (unless (valid-dtype? dtype)
    (error "morph-cast: unsupported dtype" dtype))
  (morphism-expr (gensym 'morph-)
                 'cast
                 (list m)
                 (make-unary-compute-index-fn (cast-combiner dtype))
                 (get-morphism-shape m)
                 dtype
                 `((dtype . ,dtype))
                 (get-morphism-batch-axis m)))

(define (morph-relu m)    (create-unary-morphism 'relu    m))
(define (morph-sigmoid m) (create-unary-morphism 'sigmoid m))
(define (morph-tanh-am m) (create-unary-morphism 'tanh    m))

;;; ============================================================================
;;; Helper Functions for Comparison Operations
;;; ============================================================================

(define (create-comparison-morphism operation m1 m2)
  "Create comparison morphism with broadcasting
   
   Args:
     operation: Symbol naming the comparison (gt, lt, eq, etc.)
     m1, m2: Morphisms to compare
   
   Returns:
     morphism-expr with compute-index-fn
     Result dtype is f64 (returns 0.0 or 1.0)"
  
  (unless (array-morphism? m1)
    (error "First operand must be an array morphism" m1))
  (unless (array-morphism? m2)
    (error "Second operand must be an array morphism" m2))
  
  (let* ((shape1 (get-morphism-shape m1))
         (shape2 (get-morphism-shape m2))
         
         ;; Compute result shape
         (result-shape (broadcast-shapes shape1 shape2))
         
         ;; Result is always f64 (boolean as 0.0/1.0)
         (result-dtype 'f64)
         
         ;; Create compute-index-fn; the combiner gives 1.0 or 0.0
         (index-fn (make-binary-compute-index-fn
                    shape1 shape2 result-shape
                    (get-comparison-function operation)))
         
         ;; Determine batch axis
         (batch-axis (infer-binary-batch-axis m1 m2)))
    
    (morphism-expr (gensym 'morph-)
                   operation
                   (list m1 m2)
                   index-fn
                   result-shape
                   result-dtype
                   '()
                   batch-axis)))

(define (get-comparison-function operation)
  "Return the combiner of a comparison (gt, lt, eq, ge or le), taken from
   the scalar-op table: a procedure of two numbers giving 1.0 when the
   comparison holds and 0.0 otherwise."
  (case operation
    ((gt lt eq ge le) (scalar-op-combiner operation))
    (else (error "Unknown comparison operation" operation))))

;;; ============================================================================
;;; Comparison Morphisms
;;; ============================================================================

(define (morph> m1 m2)
  "Element-wise greater-than comparison with broadcasting
   
   Returns morphism with values 0.0 (false) or 1.0 (true)"
  (create-comparison-morphism 'gt m1 m2))

(define (morph< m1 m2)
  "Element-wise less-than comparison with broadcasting
   
   Returns morphism with values 0.0 (false) or 1.0 (true)"
  (create-comparison-morphism 'lt m1 m2))

(define (morph= m1 m2)
  "Element-wise equality comparison with broadcasting
   
   Returns morphism with values 0.0 (false) or 1.0 (true)"
  (create-comparison-morphism 'eq m1 m2))

(define (morph>= m1 m2)
  "Element-wise greater-than-or-equal comparison with broadcasting
   
   Returns morphism with values 0.0 (false) or 1.0 (true)"
  (create-comparison-morphism 'ge m1 m2))

(define (morph<= m1 m2)
  "Element-wise less-than-or-equal comparison with broadcasting
   
   Returns morphism with values 0.0 (false) or 1.0 (true)"
  (create-comparison-morphism 'le m1 m2))

;;; ============================================================================
;;; Selection
;;; ============================================================================

;; The segop body of a selection: input 1 where input 0 is not zero, else
;; input 2.  A NaN condition is not zero.
(define where-body '(if (= (in 0) 0.0) (in 2) (in 1)))

(define (where-combiner c a b) (if (= c 0) b a))

;; An index function that reads an input of shape shape at the point of a
;; result of shape result-shape, by NumPy broadcasting.
(define (broadcast-input-fn shape result-shape)
  (let ((rank-diff (- (vector-length result-shape) (vector-length shape))))
    (lambda (result-idx)
      (map (lambda (idx dim) (if (= dim 1) 0 idx))
           (if (> rank-diff 0) (drop result-idx rank-diff) result-idx)
           (vector->list shape)))))

(define (morph-where c a b)
  "Element-wise selection: the element of a where c is not zero, and the
   element of b where it is, with c, a and b broadcast together.  The
   result has the promoted dtype of a and b.  Each element is copied, not
   computed, so the selection is exact for every value, infinities and
   NaNs included.  A NaN in c selects a."
  (for-each (lambda (m) (unless (array-morphism? m) (error 'morph-where "operand is not an array morphism" m)))
            (list c a b))
  (let* ((sc (get-morphism-shape c)) (sa (get-morphism-shape a)) (sb (get-morphism-shape b))
         (shape (broadcast-shapes (broadcast-shapes sc sa) sb))
         (dtype (promote-types (get-morphism-dtype a) (get-morphism-dtype b)))
         (index-fn (make-compute-index-fn
                    (list (broadcast-input-fn sc shape) (broadcast-input-fn sa shape) (broadcast-input-fn sb shape))
                    where-combiner
                    (list sc sa sb)))
         (batch-axis (infer-binary-batch-axis (if (>= (get-morphism-batch-axis c) 0) c a)
                                              (if (>= (get-morphism-batch-axis b) 0) b a))))
    (morphism-expr (gensym 'morph-) 'where (list c a b) index-fn shape dtype
                   `((body . ,where-body)) batch-axis)))

(define (morph-max a b)
  "The element-wise maximum of a and b, broadcast together: a where a >= b,
   else b (so b where either is a NaN that compares false)."
  (morph-where (morph>= a b) a b))

(define (morph-min a b)
  "The element-wise minimum of a and b: a where a <= b, else b."
  (morph-where (morph<= a b) a b))

(define (morph-clamp x lo hi)
  "x limited to the range from lo to hi, element-wise: lo where x < lo,
   hi where x > hi, else x."
  (morph-where (morph< x lo) lo (morph-where (morph> x hi) hi x)))

;;; ============================================================================
;;; Higher-Order Morphisms
;;; ============================================================================

(define (morph-map fn m)
  "Apply function element-wise to morphism
   
   Args:
     fn: Unary function to apply
     m: Input morphism
   
   Returns:
     morphism-expr with mapped values
   
   Example:
     (morph-map (lambda (x) (* x x)) m)  ; Square each element"
  
  (unless (array-morphism? m)
    (error "Operand must be an array morphism" m))
  
  (let* ((shape (get-morphism-shape m))
         (dtype (get-morphism-dtype m))
         
         ;; Create compute-index-fn
         (index-fn (make-unary-compute-index-fn fn))
         
         ;; Preserve batch axis
         (batch-axis (get-morphism-batch-axis m)))
    
    (morphism-expr (gensym 'morph-)
                   'map
                   (list m)
                   index-fn
                   shape
                   dtype
                   `((function . ,fn))
                   batch-axis)))


(define (get-reduction-function op)
  "Return the binary accumulation function for a reduction op.

  For 'mean, the accumulator is + (same as 'sum); the caller is
  responsible for the final division by reduce-size."
  (case op
    ((sum mean) +)
    ((prod)     *)
    ((max)      max)
    ((min)      min)
    (else (error "Unknown reduction operation" op))))

(define (morph-reduce op m #!optional (axes '()) (keepdims? #f) (frame-rank 0))
  "Reduce morphism along specified axes
   
   Args:
     op: Reduction operation (sum, mean, max, min, prod)
     m: Input morphism
     axes: List of axes to reduce (empty = all axes, or all cell axes
           when frame-rank is above 0)
     keepdims?: Keep reduced dimensions with size 1?
     frame-rank: Number of leading axes of m that form a frame.  Each cell
           of the frame (the array of the remaining axes at one frame
           position) is then reduced as the same reduction of that cell,
           stored in an array of its own, would be.  Reduced axes must be
           cell axes.
   
   Returns:
     reduction-morphism
   
   Examples:
     (morph-reduce 'sum m)              ; Sum all elements
     (morph-reduce 'mean m '(0))        ; Mean along axis 0
     (morph-reduce 'max m '(1 2) #t)    ; Max along axes 1,2, keep dims"
  
  (unless (array-morphism? m)
    (error "Operand must be an array morphism" m))
  
  (let* ((shape (get-morphism-shape m))
         (rank (vector-length shape))
         (_ (unless (and (integer? frame-rank) (exact? frame-rank) (<= 0 frame-rank rank))
              (error "morph-reduce: frame rank out of range" frame-rank rank)))
         
         ;; Normalize axes (handle negative indices), in increasing order
         ;; and without repetitions, so that every executor sees one form
         (normalized-axes 
          (if (null? axes)
              (iota (- rank frame-rank) frame-rank)  ; Reduce all (cell) axes
              (filter (lambda (i)
                        (member i (map (lambda (ax) (normalize-axis ax rank)) axes)))
                      (iota rank))))
         (_ (unless (every (lambda (ax) (>= ax frame-rank)) normalized-axes)
              (error "morph-reduce: reduced axes must follow the frame axes"
                     normalized-axes frame-rank)))
         
         ;; Compute result shape
         (result-shape 
          (if keepdims?
              ;; Keep dimensions with size 1
              (list->vector
               (map (lambda (i)
                      (if (member i normalized-axes)
                          1
                          (vector-ref shape i)))
                    (iota rank)))
              ;; Remove reduced dimensions
              (list->vector
               (fold-right
                (lambda (i acc)
                  (if (member i normalized-axes)
                      acc
                      (cons (vector-ref shape i) acc)))
                '()
                (iota rank)))))
         
         ;; Infer result dtype
         (result-dtype (infer-reduction-dtype op (get-morphism-dtype m)))

         ; Get source index function from operand
         (source-fn (get-index-fn m))

         ;; Get reducer function for operation
         (reducer (get-reduction-function op))
         
         ;; Create reduction index function
         (index-fn (make-reduction-index-fn source-fn normalized-axes
                                            reducer keepdims? frame-rank))
         
         ;; Compute result batch axis
         (batch-axis (get-morphism-batch-axis m))
         (result-batch-axis 
          (cond
            ((= batch-axis -1) -1)  ; Not batched
            ((member batch-axis normalized-axes)
             (if keepdims?
                 batch-axis  ; Keep same axis
                 -1))        ; Reduced away
            (else 
             ;; Adjust for removed dimensions
             (if keepdims?
                 batch-axis
                 (- batch-axis 
                    (length (filter (lambda (ax) (< ax batch-axis))
                                   normalized-axes))))))))
    
    (reduction-morphism (gensym 'morph-)
                        op
                        m
                        normalized-axes
                        index-fn
                        result-shape
                        result-dtype
                        result-batch-axis)))

;;; ============================================================================
;;; Scans
;;; ============================================================================

(define (morph-scan op m axis #!key (exclusive? #f) (reverse? #f) (init #f) (swapped? #f)
                    (neutral #f) (aux '()))
  "Scan m along axis: the cumulative sum, product, maximum or minimum, or a
   scan with a combine expression.

   Args:
     op: sum, prod, max, min, or a combine expression (lambda (a b) e),
           where e is a scalar expression (see segop.scm) of a, the value
           so far, and b, the next element, for example
           (lambda (a b) (+ (* a 0.9) b)).  e is computed in double
           precision and rounded to the result dtype at every step; a
           (cast f32 ...) inside it rounds an intermediate value.  The
           elements are combined in order, so e need not be associative.
     m: input morphism, of rank 1 or more
     axis: the scanned axis; negative values count from the end
     exclusive?: #f (inclusive) to give, at position r, the combination of
           the elements at positions 0 to r; #t (exclusive) to give that of
           the elements at 0 to r - 1, and at position 0 init, or the
           neutral element of op (0, 1, the lowest or the highest value of
           the dtype) when there is no init
     reverse?: #t to scan from the last position down to the first
     init: #f, or a morphism with the shape of m without axis and the dtype
           of the result: the value the scan starts from in each line
     swapped?: #t to combine each element with the value so far as
           (op element acc) rather than (op acc element).  The two give the
           same number, but not always the same NaN payload when both are
           NaN; for max and min they treat NaN differently (see below).
     neutral: for a combine expression, the value an exclusive scan without
           init gives at position 0 (#f when it has none; such a scan then
           needs init)
     aux: a list of arrays of m's shape for a combine expression with
           more than two variables, (lambda (a b c ...) e): at each step,
           c ... are the elements of these arrays at the position of b.
           (lambda (a b c) (+ b (* c a))), for example, is the linear
           recurrence out[r] = x[r] + c[r] * out[r-1].

   Each output is the previous output combined with one more element and
   rounded to the result dtype, as a loop over the elements in order
   computes it.  The first output of an inclusive scan is the first
   element itself (or init combined with it), so a first element -0.0 or
   NaN is kept.  max combines as (if (> x acc) x acc), so a NaN after the
   first element is passed over; min likewise with <.

   Returns:
     A morphism of m's shape and dtype (op scan); the dtype of a standard
     op follows infer-reduction-dtype, that of a combine expression is
     m's

   Examples:
     (morph-scan 'sum m 0)                    ; cumulative sum down axis 0
     (morph-scan 'max m -1 reverse?: #t)      ; running maximum from the right
     (morph-scan 'sum m 0 exclusive?: #t)     ; sums of the elements before"
  (unless (or (memq op '(sum prod max min)) (combine-expression? op))
    (error "morph-scan: op must be sum, prod, max, min or a combine expression" op))
  (unless (or (not neutral) (and (number? neutral) (pair? op)))
    (error "morph-scan: a neutral element is given only with a combine expression" neutral))
  (unless (and (list? aux) (every array-morphism? aux)
               (every (lambda (c) (equal? (get-morphism-shape c) (get-morphism-shape m))) aux))
    (error "morph-scan: aux must be a list of arrays of the operand's shape" aux))
  (unless (if (pair? op)
              (= (combine-expression-arity op) (+ 2 (length aux)))
              (null? aux))
    (error "morph-scan: the combine expression needs one variable per aux array" op (length aux)))
  (when (and (pair? op) exclusive? (not init) (not neutral))
    (error "morph-scan: an exclusive scan with a combine expression needs init or a neutral element"
           op))
  (unless (array-morphism? m)
    (error "morph-scan: operand must be an array morphism" m))
  (let* ((shape (get-morphism-shape m))
         (rank (vector-length shape))
         (_ (when (= rank 0) (error "morph-scan: operand must have rank 1 or more" shape)))
         (ax (if (and (integer? axis) (exact? axis) (< axis rank) (>= axis (- rank)))
                 (normalize-axis axis rank)
                 (error "morph-scan: axis out of range" axis rank)))
         (dtype (if (symbol? op) (infer-reduction-dtype op (get-morphism-dtype m)) (get-morphism-dtype m)))
         (line-shape (list->vector (append (take (vector->list shape) ax)
                                           (drop (vector->list shape) (+ ax 1))))))
    (when init
      (unless (array-morphism? init)
        (error "morph-scan: init must be an array morphism" init))
      (unless (equal? (get-morphism-shape init) line-shape)
        (error "morph-scan: init must have the shape of the operand without the scanned axis"
               (get-morphism-shape init) line-shape))
      (unless (eq? (get-morphism-dtype init) dtype)
        (error "morph-scan: init must have the dtype of the result"
               (get-morphism-dtype init) dtype)))
    (morphism-expr (gensym 'morph-)
                   'scan
                   (append (if init (list m init) (list m)) aux)
                   (make-scan-index-fn op ax (and exclusive? #t) (and reverse? #t) (and swapped? #t)
                                       neutral (length aux))
                   shape
                   dtype
                   (append
                    `((scan-op . ,op) (axis . ,ax) (exclusive? . ,(and exclusive? #t))
                      (reverse? . ,(and reverse? #t)) (swapped? . ,(and swapped? #t)))
                    (if neutral `((neutral . ,neutral)) '())
                    (if (pair? aux) `((aux-count . ,(length aux)) (init? . ,(and init #t))) '()))
                   (get-morphism-batch-axis m))))

(define (morph-cumsum m axis #!key (exclusive? #f) (reverse? #f) (init #f))
  "The cumulative sum of m along axis; (morph-scan 'sum m axis ...)."
  (morph-scan 'sum m axis exclusive?: exclusive? reverse?: reverse? init: init))

(define (morph-cumprod m axis #!key (exclusive? #f) (reverse? #f) (init #f))
  "The cumulative product of m along axis; (morph-scan 'prod m axis ...)."
  (morph-scan 'prod m axis exclusive?: exclusive? reverse?: reverse? init: init))

(include "gather-ops.scm")

)
