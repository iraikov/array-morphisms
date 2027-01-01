;;; test-ssa-function.scm
;;;
;;; Tests for stop-gradient views, programs with several roots, ssa-vjp
;;; with extra outputs and seeds, and compiled SSA functions
;;; (array-morphisms-function).

(import scheme (chicken base) (chicken format)
        test
        (only srfi-1 iota every fold filter-map count list-tabulate)
        srfi-4
        srfi-69
        datatype
        array-morphisms-core
        array-morphisms-basic-ops
        array-morphisms-structural-ops
        array-morphisms-realization
        array-morphisms-context
        (prefix array-morphisms-grad am:)
        array-morphisms-ssa
        array-morphisms-lift
        array-morphisms-function
        (only array-morphisms-segop make-segop-backend segop-backends segop-template-class))

;;;; ============================================================
;;;; Helpers
;;;; ============================================================

(define (arr lst shape) (morph-from-list (map exact->inexact lst) (list->vector shape) 'f64))

(define (seq n scale offset)
  (list-tabulate n (lambda (i) (+ offset (* scale (sin (+ 1.0 (* 0.7 i))))))))

(define (to-list m)
  (cases array-morphism (realize m)
    (concrete-array (data shape strides offset dtype alloc-id batch-axis)
      (map (lambda (i)
             (exact->inexact
              (typed-vector-ref data dtype
                                (multi-to-linear-index (linear-to-multi-index i shape)
                                                       strides offset))))
           (iota (shape-size shape))))
    (else (error "to-list: not concrete"))))

(define (close? a b #!optional (tol 1e-9))
  (and (= (length a) (length b))
       (every (lambda (x y) (<= (abs (- x y)) (* tol (max 1.0 (abs x) (abs y))))) a b)))

(define (tanh x) (let ((e (exp (* 2.0 x)))) (/ (- e 1.0) (+ e 1.0))))

(define (param lst shape) (am:make-var (arr lst shape) #t))
(define (input lst shape) (am:make-var (arr lst shape) #f))

(define (arg args name) (cdr (assq name args)))
(define (out outputs name) (to-list (cdr (assq name outputs))))

;; Gradients of LOSS-MV with respect to PARAMS through ssa-vjp, as lists.
(define (vjp-grads loss-mv params)
  (let* ((fwd (morphism-to-ssa loss-mv))
         (pv (filter-map (lambda (p) (ssa-constant-id fwd (am:var-value p))) params))
         (joint (ssa-vjp fwd pv (ssa-loss-binding-val fwd))))
    (map to-list (cdr (ssa-realize joint)))))

(define (count-op prog op)
  (count (lambda (b) (equal? (ssa-binding-op b) op)) (ssa-program-bindings prog)))

;;;; ============================================================
;;;; Stop-gradient
;;;; ============================================================

(test-group "stop-gradient views"

  (test-assert "the forward values are those of the input"
    (let* ((m (morph-exp (arr '(0.5 1.0 -2.0 3.0) '(2 2))))
           (s (morph-stop-gradient m)))
      (and (stop-gradient-morphism? s)
           (not (stop-gradient-morphism? m))
           (equal? (morph-shape s) (morph-shape m))
           (close? (to-list s) (to-list m)))))

  (test-assert "ssa-vjp: d/dw sum(w * stop(w)) = w, not 2 w"
    (let* ((w (param '(0.5 -1.0 2.0) '(3)))
           (loss (am:var-sum (am:var* w (am:var-stop-gradient w))))
           (g (car (vjp-grads loss (list w)))))
      (close? g '(0.5 -1.0 2.0))))

  (test-assert "eager backward!: d/dw sum(w * stop(w)) = w"
    (let* ((w (param '(0.5 -1.0 2.0) '(3)))
           (loss (am:var-sum (am:var* w (am:var-stop-gradient w)))))
      (am:backward! loss)
      (close? (to-list (am:var-grad w)) '(0.5 -1.0 2.0))))

  (test-assert "a subgraph reached only through stop-gradient gets no backward bindings"
    (let* ((w (param '(0.1 0.2 0.3 0.4) '(2 2)))
           (x (input '(1.0 2.0 3.0 4.0) '(2 2)))
           (chain (am:var-tanh (am:var-matmul (am:var-tanh (am:var-matmul x w)) w)))
           (loss-stop (am:var-sum (am:var* w (am:var-stop-gradient chain))))
           (loss-const (am:var-sum (am:var* w (input (to-list (am:var-value chain)) '(2 2)))))
           (n-bwd (lambda (loss)
                    (let* ((fwd (morphism-to-ssa loss))
                           (n-fwd (length (ssa-program-bindings fwd)))
                           (pv (list (ssa-constant-id fwd (am:var-value w))))
                           (joint (parameterize ((segop-fusion #f))
                                    (ssa-vjp fwd pv (ssa-loss-binding-val fwd)))))
                      (- (length (ssa-program-bindings joint)) n-fwd)))))
      (= (n-bwd loss-stop) (n-bwd loss-const))))

  (test-assert "the gradient through stop-gradient matches the constant form"
    (let* ((w (param '(0.1 0.2 0.3 0.4) '(2 2)))
           (x (input '(1.0 2.0 3.0 4.0) '(2 2)))
           (chain (am:var-tanh (am:var-matmul x w)))
           (g1 (car (vjp-grads (am:var-sum (am:var* w (am:var-stop-gradient chain))) (list w))))
           (g2 (car (vjp-grads (am:var-sum (am:var* w (input (to-list (am:var-value chain)) '(2 2))))
                               (list w)))))
      (close? g1 g2)))

  (test-assert "lifted: stop-gradient inside var-lift keeps its effect on every cell"
    ;; cells xc of length 2, loss = sum over cells of stop(xc * W) * W:
    ;; dW[j] = sum_f x[f, j] W[j]
    (let* ((x-data '(1.0 2.0 3.0 4.0 5.0 6.0))
           (W (param '(0.5 -2.0) '(2)))
           (x (input x-data '(3 2)))
           (y (am:var-lift (lambda (xc)
                             (morph* (morph-stop-gradient (morph* xc (am:var-value W)))
                                     (am:var-value W)))
                           1 x))
           (g (car (vjp-grads (am:var-sum y) (list W)))))
      (close? g (list (* 0.5 (+ 1.0 3.0 5.0)) (* -2.0 (+ 2.0 4.0 6.0)))))))

;;;; ============================================================
;;;; Several roots, extra outputs and seeds
;;;; ============================================================

(test-group "programs with several roots"

  (test-assert "one output per root, shared values computed once"
    (let* ((x (input '(0.1 0.2 0.3) '(3)))
           (s (am:var-exp x))
           (r1 (am:var+ s s))
           (r2 (am:var* s s))
           (prog (morphism-to-ssa (list r1 r2)))
           (res (ssa-realize prog))
           (e (map exp '(0.1 0.2 0.3))))
      (and (= 2 (length (ssa-program-outputs prog)))
           (= 1 (count-op prog 'exp))
           (close? (to-list (car res)) (map (lambda (v) (* 2 v)) e))
           (close? (to-list (cadr res)) (map (lambda (v) (* v v)) e)))))

  (test-assert "ssa-value-of finds bindings and constants"
    (let* ((xm (arr '(1.0 2.0) '(2)))
           (x (am:make-var xm #f))
           (y (am:var-exp x))
           (prog (morphism-to-ssa y)))
      (and (ssa-binding-ref? (ssa-value-of prog (am:var-value y)))
           (ssa-const-ref? (ssa-value-of prog xm))
           (not (ssa-value-of prog (arr '(3.0) '(1)))))))

  (test-assert "extra outputs follow the gradients and hold the forward values"
    (let* ((w (param '(0.3 -0.4 0.5 0.6) '(2 2)))
           (x (input '(1.0 2.0 3.0 4.0) '(2 2)))
           (h (am:var-tanh (am:var-matmul x w)))
           (loss (am:var-sum (am:var* h h)))
           (fwd (morphism-to-ssa (list loss h)))
           (h-val (cadr (ssa-program-outputs fwd)))
           (pv (list (ssa-constant-id fwd (am:var-value w))))
           (joint (ssa-vjp fwd pv (car (ssa-program-outputs fwd)) extra-outputs: (list h-val)))
           (res (ssa-realize joint)))
      (and (= 3 (length res))
           (close? (to-list (caddr res)) (to-list (am:var-value h)))
           (close? (to-list (cadr res)) (car (vjp-grads loss (list w)))))))

  (test-assert "seeded gradients equal those of sum(seed * output)"
    (let* ((w (param '(0.3 -0.4 0.5 0.6 0.7 -0.8) '(2 3)))
           (x (input '(1.0 2.0 3.0 4.0) '(2 2)))
           (h (am:var-tanh (am:var-matmul x w)))
           (c-list '(1.0 -2.0 0.5 3.0 0.25 -1.0))
           (fwd (morphism-to-ssa h))
           (cid (gensym 'seed-))
           (_ (hash-table-set! (ssa-program-constants fwd) cid (arr c-list '(2 3))))
           (pv (list (ssa-constant-id fwd (am:var-value w))))
           (joint (ssa-vjp fwd pv #f
                           extra-outputs: (ssa-program-outputs fwd)
                           seeds: (list (cons (car (ssa-program-outputs fwd)) (const-ref cid)))))
           (res (ssa-realize joint))
           (expected (car (vjp-grads (am:var-sum (am:var* h (input c-list '(2 3)))) (list w)))))
      (and (= 2 (length res))
           (close? (to-list (car res)) expected)
           (close? (to-list (cadr res)) (to-list (am:var-value h))))))

  (test-assert "a loss and a seed add up"
    (let* ((w (param '(0.3 -0.4 0.5 0.6) '(2 2)))
           (x (input '(1.0 2.0 3.0 4.0) '(2 2)))
           (h (am:var-tanh (am:var-matmul x w)))
           (loss (am:var-mean (am:var* h h)))
           (c-list '(1.0 -2.0 0.5 3.0))
           (fwd (morphism-to-ssa (list loss h)))
           (cid (gensym 'seed-))
           (_ (hash-table-set! (ssa-program-constants fwd) cid (arr c-list '(2 2))))
           (pv (list (ssa-constant-id fwd (am:var-value w))))
           (joint (ssa-vjp fwd pv (car (ssa-program-outputs fwd))
                           seeds: (list (cons (cadr (ssa-program-outputs fwd)) (const-ref cid)))))
           (res (ssa-realize joint))
           (expected (car (vjp-grads (am:var+ loss (am:var-sum (am:var* h (input c-list '(2 2)))))
                                     (list w)))))
      (close? (to-list (cadr res)) expected))))

;;;; ============================================================
;;;; SSA functions
;;;; ============================================================

;; f(x, w, b, s) over several instruction kinds: a matrix product, a
;; row broadcast of b, a batched product with a shared matrix, a
;; transposed view, a reduction over an axis, an element-wise chain and a
;; scalar argument s of shape (1).
(define (kinds-build args)
  (let* ((x (arg args 'x))          ; (2 3 4)
         (w (arg args 'w))          ; (4 4)
         (b (arg args 'b))          ; (4)
         (s (arg args 's))          ; (1)
         (h (am:var+ (am:var-matmul x w) b))                    ; batched, (2 3 4)
         (e (am:var-tanh (am:var* h s)))
         (flat (am:var-reshape e '(6 4)))
         (t (am:var-matmul (am:var-transpose flat '(1 0)) flat)) ; (4 4)
         (r (am:var-sum e '(2))))                               ; (2 3)
    `((t . ,t) (r . ,r) (e . ,e))))

(define (kinds-direct x w b s)
  ;; The same outputs by plain realization.
  (let* ((out (kinds-build `((x . ,(am:make-var x #f)) (w . ,(am:make-var w #f))
                             (b . ,(am:make-var b #f)) (s . ,(am:make-var s #f))))))
    (map (lambda (o) (cons (car o) (to-list (am:var-value (cdr o))))) out)))

(define (kinds-args k)
  `((x . ,(arr (seq 24 1.0 (* 0.1 k)) '(2 3 4)))
    (w . ,(arr (seq 16 0.5 (* -0.2 k)) '(4 4)))
    (b . ,(arr (seq 4 0.3 k) '(4)))
    (s . ,(arr (list (+ 0.5 k)) '(1)))))

(define (outputs-match? outputs expected)
  (every (lambda (e) (close? (out outputs (car e)) (cdr e) 1e-9)) expected))

(test-group "SSA functions: outputs and rebinding"

  (let ((f (make-ssa-function kinds-build)))
    (test-assert "several outputs equal plain realization; every argument is rebound on each call"
      (every (lambda (k)
               (let* ((a (kinds-args k))
                      (expected (kinds-direct (arg a 'x) (arg a 'w) (arg a 'b) (arg a 's))))
                 (let-values (((outputs grads) (ssa-function-call f a)))
                   (and (null? grads) (outputs-match? outputs expected)))))
             '(0 1 2 3)))
    (test "one specialization for one signature" 1
      (length (ssa-function-specializations f)))
    (test "the calls replayed it" 4
      (cdr (assq 'calls (car (ssa-function-stats f)))))
    (test-assert "the buffer pool is no larger than the memory of the first call"
      (let ((memory (cdr (assq 'memory (car (ssa-function-stats f))))))
        (and (eq? 'replay (cdr (assq 'mode memory)))
             (< 0 (cdr (assq 'bytes memory)))
             (<= (cdr (assq 'bytes memory)) (cdr (assq 'allocated-bytes memory))))))))

(test-group "SSA functions: specializations"

  (let* ((f (make-ssa-function
             (lambda (args) `((y . ,(am:var-exp (arg args 'x)))))))
         (call (lambda (lst shape)
                 (let-values (((o g) (ssa-function-call f `((x . ,(arr lst shape))))))
                   (out o 'y)))))
    (test-assert "a second shape compiles a second specialization"
      (and (close? (call '(0.0 1.0) '(2)) (map exp '(0.0 1.0)))
           (close? (call '(0.0 1.0 2.0) '(3)) (map exp '(0.0 1.0 2.0)))
           (close? (call '(2.0 3.0) '(2)) (map exp '(2.0 3.0)))
           (= 2 (length (ssa-function-specializations f)))))
    (test "returning to the first shape reuses it" '((x (2) f64))
      (car (ssa-function-specializations f)))
    (ssa-function-forget! f)
    (test "forget! drops all specializations" 0
      (length (ssa-function-specializations f))))

  (let ((f (make-ssa-function (lambda (args) `((y . ,(am:var-exp (arg args 'x)))))
                              max-specializations: 2)))
    (for-each (lambda (n) (ssa-function-call f `((x . ,(arr (iota n) (list n))))))
              '(1 2 3))
    (test "max-specializations drops the least recently used"
      '(((x (3) f64)) ((x (2) f64)))
      (ssa-function-specializations f))))

;; A tiny network for gradient tests: loss = sum(tanh(x w + b)^2) / 2.
(define (net-build args)
  (let* ((h (am:var-tanh (am:var+ (am:var-matmul (arg args 'x) (arg args 'w)) (arg args 'b))))
         (loss (am:var* (am:var-sum (am:var* h h)) (am:make-var (arr '(0.5) '(1)) #f))))
    `((loss . ,loss) (h . ,h))))

(define (net-args k)
  `((x . ,(arr (seq 6 1.0 (* 0.1 k)) '(2 3)))
    (w . ,(arr (seq 12 0.4 (* 0.05 k)) '(3 4)))
    (b . ,(arr (seq 4 0.2 0.0) '(4)))))

(define (loss-value build args)
  (let ((o (build (map (lambda (a) (cons (car a) (am:make-var (cdr a) #f))) args))))
    (car (to-list (am:var-value (cdr (assq 'loss o)))))))

(define (finite-difference build args name #!optional (eps 1e-6))
  ;; Central differences of the loss with respect to argument NAME.
  (let* ((m (arg args name))
         (vals (to-list m))
         (shape (vector->list (morph-shape m))))
    (map (lambda (i)
           (let ((with (lambda (d)
                         (loss-value build
                                     (map (lambda (a)
                                            (if (eq? (car a) name)
                                                (cons name (arr (map (lambda (v j) (if (= i j) (+ v d) v))
                                                                     vals (iota (length vals)))
                                                                shape))
                                                a))
                                          args)))))
             (/ (- (with eps) (with (- eps))) (* 2 eps))))
         (iota (length vals)))))

(test-group "SSA functions: gradients"

  (let ((f (make-ssa-function net-build wrt: '(w b) scalar-output: 'loss)))
    (test-assert "gradients match finite differences on every call"
      (every (lambda (k)
               (let ((a (net-args k)))
                 (let-values (((o g) (ssa-function-call f a)))
                   (and (close? (out o 'loss) (list (loss-value net-build a)))
                        (close? (to-list (arg g 'w)) (finite-difference net-build a 'w) 1e-6)
                        (close? (to-list (arg g 'b)) (finite-difference net-build a 'b) 1e-6)
                        (not (assq 'x g))))))
             '(0 1 2)))
    (test-assert "the non-loss output is the forward value"
      (let ((a (net-args 5)))
        (let-values (((o g) (ssa-function-call f a)))
          (close? (out o 'h)
                  (to-list (am:var-value (cdr (assq 'h (net-build
                                                         (map (lambda (e) (cons (car e) (am:make-var (cdr e) #f)))
                                                              a)))))))))))

  (let ((f (make-ssa-function net-build wrt: (lambda (name) (memq name '(w))) scalar-output: 'loss)))
    (test-assert "wrt may be a predicate"
      (let-values (((o g) (ssa-function-call f (net-args 0))))
        (equal? (map car g) '(w)))))

  (test-assert "an argument in wrt that the outputs do not use gets zeros"
    (let ((f (make-ssa-function (lambda (args) `((loss . ,(am:var-sum (arg args 'x)))))
                                wrt: '(x u) scalar-output: 'loss)))
      (let-values (((o g) (ssa-function-call f `((x . ,(arr '(1.0 2.0) '(2)))
                                                 (u . ,(arr '(5.0 6.0 7.0) '(3)))))))
        (and (close? (to-list (arg g 'x)) '(1.0 1.0))
             (close? (to-list (arg g 'u)) '(0.0 0.0 0.0))))))

  (let* ((c-list '(1.0 -2.0 0.5 3.0 0.25 -1.0 2.0 0.0))
         (f (make-ssa-function net-build wrt: '(w) cotangents: '(h)))
         (g-ref (make-ssa-function
                 (lambda (args)
                   `((loss . ,(am:var-sum (am:var* (cdr (assq 'h (net-build args))) (arg args 'c))))))
                 wrt: '(w) scalar-output: 'loss)))
    (test-assert "cotangent mode equals the gradient of sum(c * output)"
      (let ((a (net-args 1)))
        (let-values (((o g) (ssa-function-call f a cotangents: `((h . ,(arr c-list '(2 4))))))
                     ((o2 g2) (ssa-function-call g-ref (cons (cons 'c (arr c-list '(2 4))) a))))
          (and (not (assq 'loss-is-missing o))
               (close? (to-list (arg g 'w)) (to-list (arg g2 'w)))))))
    (test-assert "the cotangent is rebound on every call"
      (let ((a (net-args 1))
            (c2 (map (lambda (v) (* -3 v)) c-list)))
        (let-values (((o g) (ssa-function-call f a cotangents: `((h . ,(arr c2 '(2 4))))))
                     ((o2 g2) (ssa-function-call g-ref (cons (cons 'c (arr c2 '(2 4))) a))))
          (close? (to-list (arg g 'w)) (to-list (arg g2 'w))))))))

(test-group "SSA functions: lifetime and binding"

  (let ((f (make-ssa-function (lambda (args) `((y . ,(am:var-exp (arg args 'x))))))))
    (test-assert "copy?: #t keeps a result across calls; into: writes the given vector"
      (let*-values (((o1 g1) (ssa-function-call f `((x . ,(arr '(0.0 1.0) '(2)))) copy?: #t))
                    ((dest) (make-f64vector 2 0.0))
                    ((o2 g2) (ssa-function-call f `((x . ,(arr '(2.0 3.0) '(2)))) into: `((y . ,dest)))))
        (and (close? (out o1 'y) (map exp '(0.0 1.0)))
             (close? (f64vector->list dest) (map exp '(2.0 3.0)))
             (close? (out o2 'y) (map exp '(2.0 3.0))))))
    (test-assert "a transposed view is copied before binding"
      (let* ((m (realize (morph-transpose (arr '(1.0 2.0 3.0 4.0 5.0 6.0) '(2 3)) '(1 0)))))
        (let-values (((o g) (ssa-function-call f `((x . ,m)))))
          (close? (out o 'y) (map exp '(1.0 4.0 2.0 5.0 3.0 6.0)))))))

  ;; z = tanh(z w + x), iterated with the output fed back as the next
  ;; input: the output is a pool buffer of the same specialization.
  (let ((f (make-ssa-function
            (lambda (args)
              `((z . ,(am:var-tanh (am:var+ (am:var-matmul (arg args 'z) (arg args 'w)) (arg args 'x)))))))))
    (test-assert "an output fed back as an argument of the same function"
      (let* ((w (arr (seq 4 0.6 0.0) '(2 2)))
             (x (arr '(0.1 -0.2 0.3 0.4) '(2 2)))
             (step (lambda (z)
                     (map (lambda (i)
                            (let ((r (quotient i 2)) (c (remainder i 2)) (wl (to-list w)) (xl (to-list x)))
                              (tanh (+ (* (list-ref z (* 2 r)) (list-ref wl c))
                                       (* (list-ref z (+ 1 (* 2 r))) (list-ref wl (+ 2 c)))
                                       (list-ref xl i)))))
                          (iota 4)))))
        (let loop ((k 0) (z (arr '(0.0 0.0 0.0 0.0) '(2 2))) (z-ref '(0.0 0.0 0.0 0.0)))
          (if (= k 5)
              (close? (to-list z) z-ref 1e-12)
              (let-values (((o g) (ssa-function-call f `((z . ,z) (w . ,w) (x . ,x)))))
                (loop (+ k 1) (arg o 'z) (step z-ref)))))))))

(test-group "SSA functions: stop-gradient inside a function"

  ;; T - 1 detached iterations of z = tanh(z w + x), then one live one:
  ;; the gradient is that of the live iteration from the detached state.
  (let* ((T 3)
         (iterate (lambda (z w x) (am:var-tanh (am:var+ (am:var-matmul z w) x))))
         (f (make-ssa-function
             (lambda (args)
               (let* ((w (arg args 'w)) (x (arg args 'x))
                      (z (let loop ((t 1) (z (arg args 'z)))
                           (if (< t T) (loop (+ t 1) (am:var-stop-gradient (iterate z w x))) z)))
                      (z-live (iterate z w x)))
                 `((loss . ,(am:var-sum (am:var* z-live z-live)))
                   (z . ,(am:var-stop-gradient z-live)))))
             wrt: '(w) scalar-output: 'loss))
         (live (make-ssa-function
                (lambda (args)
                  (let ((z (iterate (arg args 'z) (arg args 'w) (arg args 'x))))
                    `((loss . ,(am:var-sum (am:var* z z))))))
                wrt: '(w) scalar-output: 'loss))
         (detached (make-ssa-function
                    (lambda (args)
                      `((z . ,(iterate (iterate (arg args 'z) (arg args 'w) (arg args 'x))
                                       (arg args 'w) (arg args 'x)))))))
         (w (arr (seq 4 0.7 0.1) '(2 2)))
         (x (arr '(0.1 -0.2 0.3 0.4) '(2 2)))
         (z0 (arr '(0.5 0.5 -0.5 0.25) '(2 2))))
    (test-assert "the gradient is that of the live iteration only"
      (let*-values (((o g) (ssa-function-call f `((z . ,z0) (w . ,w) (x . ,x))))
                    ((od gd) (ssa-function-call detached `((z . ,z0) (w . ,w) (x . ,x)) copy?: #t))
                    ((ol gl) (ssa-function-call live `((z . ,(arg od 'z)) (w . ,w) (x . ,x)))))
        (and (close? (out o 'loss) (out ol 'loss) 1e-12)
             (close? (to-list (arg g 'w)) (to-list (arg gl 'w)) 1e-12))))))

(test-group "SSA functions: arguments selected for gradients"

  ;; The predicate is read on every call: the arguments it selects are
  ;; part of what identifies a specialization.
  (let* ((chosen '(w))
         (f (make-ssa-function net-build wrt: (lambda (n) (and (memq n chosen) #t)) scalar-output: 'loss))
         (a (net-args 1)))
    (let-values (((o g) (ssa-function-call f a)))
      (test "the first call differentiates w" '(w) (map car g)))
    (set! chosen '(w b))
    (let-values (((o g) (ssa-function-call f a)))
      (test "after the predicate changes, b and w" '(b w) (map car g))
      (test-assert "with the gradient of b"
        (close? (to-list (arg g 'b)) (finite-difference net-build a 'b) 1e-6)))
    (test "two specializations with the same shapes" 2
      (length (ssa-function-specializations f)))
    (test "stats name the arguments differentiated" '(b w)
      (cdr (assq 'wrt (car (ssa-function-stats f)))))))

(test-group "SSA functions: cotangents for every output"

  (let* ((f (make-ssa-function
             (lambda (args)
               (let ((x (arg args 'x)) (w (arg args 'w)))
                 `((p . ,(am:var-matmul x w)) (q . ,(am:var-sum (am:var-exp w))))))
             wrt: '(w) cotangents: 'all))
         (x (arr (seq 6 1.0 0.0) '(2 3)))
         (w (arr (seq 6 0.5 0.1) '(3 2)))
         (cp (arr '(1.0 -2.0 0.5 3.0) '(2 2)))
         (cq (morph-from-list '(2.0) '#() 'f64))
         ;; Gradient of sum(cp * x w) + cq * sum(exp(w)): x^T cp + cq exp(w).
         (expected (let ((xt (to-list (morph-transpose x '#(1 0))))
                         (cpl (to-list cp)))
                     (map (lambda (i)
                            (let ((r (quotient i 2)) (c (remainder i 2)))
                              (+ (fold + 0.0 (map (lambda (k)
                                                    (* (list-ref xt (+ (* r 2) k))
                                                       (list-ref cpl (+ (* k 2) c))))
                                                  '(0 1)))
                                 (* 2.0 (exp (list-ref (to-list w) i))))))
                          (iota 6)))))
    (let-values (((o g) (ssa-function-call f `((x . ,x) (w . ,w))
                                           cotangents: `((p . ,cp) (q . ,cq)))))
      (test-assert "the gradient sums the products with both cotangents"
        (close? (to-list (arg g 'w)) expected 1e-12)))
    (test-error "every output needs a cotangent"
      (ssa-function-call f `((x . ,x) (w . ,w)) cotangents: `((p . ,cp))))))

(test-group "SSA functions: a context of the caller"

  (let* ((ctx (make-morphism-context))
         (f (make-ssa-function (lambda (args) `((y . ,(am:var-exp (arg args 'x)))))
                               context: ctx)))
    (let-values (((o g) (ssa-function-call f `((x . ,(arr '(0.0 1.0) '(2)))))))
      (test-assert "the first call traces in the given context"
        (and (eq? (context-mode ctx) 'replay)
             (close? (out o 'y) (map exp '(0.0 1.0))))))
    (let-values (((o g) (ssa-function-call f `((x . ,(arr '(2.0 3.0) '(2)))))))
      (test-assert "later calls replay in it" (close? (out o 'y) (map exp '(2.0 3.0)))))
    (test-error "arguments of another shape are an error"
      (ssa-function-call f `((x . ,(arr '(1.0 2.0 3.0) '(3))))))
    (test-error "a context already used cannot compile another function"
      (ssa-function-call (make-ssa-function (lambda (args) `((y . ,(arg args 'x)))) context: ctx)
                         `((x . ,(arr '(1.0) '(1))))))))

(test-group "SSA functions: tracing on the arguments"

  ;; BUILD reaches w through its closure, as a layer holding its weights
  ;; does, and also receives it as an argument to differentiate.
  (let* ((w0 (arr (seq 12 0.4 0.0) '(3 4)))
         (captured (am:make-var w0 #t))
         (build (lambda (args)
                  (let ((h (am:var-tanh (am:var-matmul (arg args 'x) captured))))
                    `((loss . ,(am:var-sum (am:var* h h)))))))
         (f (make-ssa-function build wrt: '(w) scalar-output: 'loss trace-with-arguments?: #t))
         (x (arr (seq 6 1.0 0.2) '(2 3)))
         (fd-loss (lambda (wl)
                    (let ((h (map (lambda (i)
                                    (let ((r (quotient i 4)) (c (remainder i 4)))
                                      (tanh (fold + 0.0
                                                  (map (lambda (k)
                                                         (* (list-ref (to-list x) (+ (* r 3) k))
                                                            (list-ref wl (+ (* k 4) c))))
                                                       '(0 1 2))))))
                                  (iota 8))))
                      (fold + 0.0 (map * h h)))))
         (fd (lambda (wl)
               (map (lambda (i)
                      (let ((at (lambda (d) (fd-loss (map (lambda (v j) (if (= i j) (+ v d) v))
                                                          wl (iota 12))))))
                        (/ (- (at 1e-6) (at -1e-6)) 2e-6)))
                    (iota 12)))))
    (let-values (((o g) (ssa-function-call f `((x . ,x) (w . ,w0)))))
      (test-assert "an argument reached through the closure is differentiated"
        (and (close? (out o 'loss) (list (fd-loss (to-list w0))))
             (close? (to-list (arg g 'w)) (fd (to-list w0)) 1e-6))))
    (let* ((w1 (arr (seq 12 0.3 0.1) '(3 4))))
      (let-values (((o g) (ssa-function-call f `((x . ,x) (w . ,w1)))))
        (test-assert "and is rebound like any argument"
          (and (close? (out o 'loss) (list (fd-loss (to-list w1))))
               (close? (to-list (arg g 'w)) (fd (to-list w1)) 1e-6))))))

  (let* ((x (arr '(1.0 2.0) '(2)))
         (f (make-ssa-function (lambda (args) `((y . ,(am:var+ (arg args 'a) (am:var* (arg args 'b) (arg args 'b))))))
                               trace-with-arguments?: #t)))
    (let-values (((o g) (ssa-function-call f `((a . ,x) (b . ,x)))))
      (test-assert "one array bound to two arguments keeps them apart"
        (close? (out o 'y) '(2.0 6.0))))
    (let-values (((o g) (ssa-function-call f `((a . ,x) (b . ,(arr '(3.0 4.0) '(2)))))))
      (test-assert "so that they can be bound separately later"
        (close? (out o 'y) '(10.0 18.0))))))

(test-group "SSA functions: describing a specialization"
  (let* ((f (make-ssa-function net-build wrt: '(w b) scalar-output: 'loss))
         (a (net-args 0)))
    (test "no specialization before the first call" #f (ssa-function-specialization f a))
    (let-values (((o g) (ssa-function-call f a)))
      (let* ((d (ssa-function-specialization f a))
             (prog (cdr (assq 'program d)))
             (constants (ssa-program-constants prog))
             (outputs (ssa-program-outputs prog)))
        (test-assert "every bound argument is a program constant"
          (every (lambda (e) (or (not (cdr e)) (hash-table-exists? constants (cdr e))))
                 (cdr (assq 'arguments d))))
        (test "the outputs and gradients are named as the call returns them"
          (list (map car o) (map car g))
          (list (map car (cdr (assq 'outputs d))) (map car (cdr (assq 'gradients d)))))
        (test "the scalar output" 'loss (cdr (assq 'scalar-output d)))
        (test-assert "positions index the program's outputs"
          (every (lambda (e) (and (integer? (cdr e)) (< (cdr e) (length outputs))))
                 (append (cdr (assq 'outputs d)) (cdr (assq 'gradients d)))))
        (test-assert "the description does not reorder the specializations"
          (let ((other (map (lambda (e) (cons (car e) (arr (seq 4 1.0 0.0) '(2 2))))
                            `((x) (w) (b)))))
            (and (not (ssa-function-specialization f other))
                 (eq? prog (cdr (assq 'program (ssa-function-specialization f a)))))))))))

(test-group "SSA functions: the scalar output keyword"
  (test-error "the keyword loss: is refused rather than ignored"
              (make-ssa-function net-build wrt: '(w) loss: 'loss)))

(test-group "SSA functions: unused arguments"
  (let ((f (make-ssa-function (lambda (args) `((y . ,(am:var-exp (arg args 'x))))))))
    (ssa-function-call f `((x . ,(arr '(1.0) '(1))) (unread . ,(arr '(2.0) '(1)))))
    (test "stats list the arguments the program does not read" '(unread)
      (cdr (assq 'unused (car (ssa-function-stats f)))))))

(test-group "SSA functions: outputs bound again under another name"

  ;; An output wrapped as a new array (as a tensor over its data is) and
  ;; bound as the next call's argument is copied before the call, since
  ;; its buffer belongs to the pool the call writes into.
  (let* ((iterate (lambda (z w x) (am:var-tanh (am:var+ (am:var-matmul z w) x))))
         (f (make-ssa-function
             (lambda (args)
               (let* ((w (arg args 'w)) (x (arg args 'x))
                      (z (iterate (iterate (iterate (arg args 'z) w x) w x) w x)))
                 `((z . ,z) (s . ,(am:var-sum (am:var* z z))))))))
         (w (arr (seq 9 0.6 0.0) '(3 3)))
         (x (arr (seq 9 0.3 0.1) '(3 3)))
         (rewrap (lambda (m)
                   (cases array-morphism m
                     (concrete-array (data shape strides offset dtype alloc-id batch-axis)
                       (make-morphism data (vector->list shape) dtype))
                     (else (error "not concrete")))))
         (reference (lambda (z)
                      (let ((v (lambda (m) (am:make-var m #f))))
                        (to-list (am:var-value (iterate (iterate (iterate (v z) (v w) (v x))
                                                                 (v w) (v x))
                                                        (v w) (v x))))))))
    (test-assert "every step equals the reference"
      (let loop ((k 0) (z (arr (seq 9 0.5 0.0) '(3 3))) (z-ref (arr (seq 9 0.5 0.0) '(3 3))))
        (or (= k 5)
            (let-values (((o g) (ssa-function-call f `((z . ,z) (w . ,w) (x . ,x)))))
              (let ((expected (reference z-ref)))
                (and (close? (out o 'z) expected 1e-12)
                     (loop (+ k 1) (rewrap (arg o 'z)) (arr expected '(3 3)))))))))))


(import (only array-morphisms-device-array device-put device-get host-device device-array-live?)
        (only (chicken condition) get-condition-property)
        (only (chicken string) substring-index))

;; True when THUNK signals an error whose message contains TEXT.
(define (fails-with? text thunk)
  (handle-exceptions e
    (let ((m (get-condition-property e 'exn 'message #f)))
      (and (string? m) (substring-index text m) #t))
    (thunk)
    #f))

(test-group "SSA functions: an update inside the call"

  ;; Least squares in w, with an SGD step on w inside the call; u is a
  ;; parameter the loss does not reach, so its gradient is zero.
  (let* ((x (arr (seq 6 0.5 0.1) '(3 2)))
         (t (arr '(1 0 2) '(3 1)))
         (w0 (arr '(0.1 -0.2) '(2 1)))
         (u0 (arr '(0.3 0.4) '(2)))
         (lr (arr '(0.05) '(1)))
         (build (lambda (args)
                  (let ((d (am:var- (am:var-matmul (arg args 'x) (arg args 'w)) (arg args 't))))
                    `((loss . ,(am:var-mean (am:var* d d)))))))
         (sgd (lambda (args grads)
                (let ((lr (am:var-value (arg args 'lr))))
                  (map (lambda (n)
                         (cons (if (eq? n 'w) 'w-new 'u-new)
                               (morph- (am:var-value (arg args n)) (morph* lr (am:var-value (arg grads n))))))
                       '(w u)))))
         (plain (make-ssa-function build wrt: '(w u) scalar-output: 'loss))
         (fused (make-ssa-function build wrt: '(w u) scalar-output: 'loss name: 'fused
                                   update: sgd update-arguments: '(lr)
                                   donate: '((w-new . w) (u-new . u))))
         (by-hand (lambda (steps)
                    (let loop ((k 0) (w w0) (losses '()))
                      (if (= k steps)
                          (values (reverse losses) (to-list w))
                          (let-values (((o g) (ssa-function-call plain `((x . ,x) (w . ,w) (u . ,u0) (t . ,t)) copy?: #t)))
                            (loop (+ k 1) (realize (morph- w (morph* lr (arg g 'w))))
                                  (cons (out o 'loss) losses))))))))
    (let-values (((ref-losses ref-w) (by-hand 3)))
      (let loop ((k 0) (w (device-put w0 (host-device))) (u (device-put u0 (host-device))) (losses '()) (grads '()))
        (if (< k 3)
            (let-values (((o g) (ssa-function-call fused `((x . ,x) (w . ,w) (u . ,u) (t . ,t) (lr . ,lr)))))
              (loop (+ k 1) (arg o 'w-new) (arg o 'u-new) (cons (out o 'loss) losses) (cons g grads)))
            (begin
              (test "the losses equal those of the step and the update by hand" ref-losses (reverse losses))
              (test "and so does the parameter" ref-w (to-list (device-get w)))
              (test "a parameter no gradient reaches is left as it was" (to-list u0) (to-list (device-get u)))
              (test-assert "the calls return no gradients" (every null? grads))))))
    (let ((w (device-put w0 (host-device))))
      (let-values (((o g) (ssa-function-call fused `((x . ,x) (w . ,w) (u . ,(device-put u0 (host-device)))
                                                     (t . ,t) (lr . ,lr)))))
        (test-assert "the parameter's device array is consumed by its donated update"
          (not (device-array-live? w)))))
    (test-assert "the update's outputs must not repeat the build's"
      (let ((f (make-ssa-function build wrt: '(w) scalar-output: 'loss name: 'clash
                                  update: (lambda (args grads) `((loss . ,(am:var-value (arg grads 'w))))))))
        (fails-with? "the update returns loss, which the build returns too"
                     (lambda () (ssa-function-call f `((x . ,x) (w . ,w0) (t . ,t)))))))
    (test-assert "update-arguments: needs update:"
      (fails-with? "no update: is given" (lambda () (make-ssa-function build update-arguments: '(lr)))))
    (test-assert "a loop with until: refuses a function with an update"
      (fails-with? "without its update" (lambda () (ssa-function-loop-function fused 'w-new))))))

(test-group "SSA functions: the fusion policy of the update's part"

  ;; A loss whose forward and backward parts have element-wise chains,
  ;; and an update that is a chain of three maps over w: the part that
  ;; update: adds.
  (let* ((x (arr (seq 8 0.5 0.1) '(8)))
         (w0 (arr (seq 8 0.3 -0.2) '(8)))
         (decay (arr (list-tabulate 8 (lambda (i) 0.999)) '(8)))
         (lr (arr '(0.05) '(1)))
         (build (lambda (args)
                  (let* ((y (am:var* (arg args 'x) (arg args 'w)))
                         (z (am:var+ (am:var-tanh y) (arg args 'x))))
                    `((loss . ,(am:var-mean (am:var* z z)))))))
         (update (lambda (args grads)
                   (let* ((step (morph* (am:var-value (arg args 'lr)) (am:var-value (arg grads 'w))))
                          (moved (morph- (am:var-value (arg args 'w)) step)))
                     `((w-new . ,(morph* moved (am:var-value (arg args 'decay))))))))
         (make (lambda (policy)
                 (make-ssa-function build wrt: '(w) scalar-output: 'loss name: 'policy-test
                                    update: update update-arguments: '(lr decay)
                                    donate: '((w-new . w)) update-fusion: policy)))
         ;; Calls a fresh function with the given part policy once and
         ;; returns the new w, the loss and the fusion statistics of its
         ;; first trace.
         (run (lambda (policy)
                (let-values (((o g) (ssa-function-call (make policy)
                                                       `((x . ,x) (w . ,(device-put w0 (host-device)))
                                                         (lr . ,lr) (decay . ,decay)))))
                  (list (to-list (device-get (arg o 'w-new))) (out o 'loss) (ssa-fusion-pass-stats)))))
         (stat (lambda (r key) (cdr (assq key (caddr r)))))
         ;; A stand-in code generator: it would run any fused map natively,
         ;; but asks the default policy to make no fusion of any class.
         (stand-in (make-segop-backend 'stand-in-codegen (lambda (s) #f) kind: 'codegen
                                       native?: (lambda (tpl) (not (segop-template-class tpl))))))
    (let ((plain (run #t)) (all (run 'all)))
      (test "without a part policy and without native backends, nothing is fused" 0 (stat plain 'fusions))
      (test-assert "the policy all fuses within the update's part" (> (stat all 'part-fusions) 0))
      (test "and only there" (stat all 'part-fusions) (stat all 'fusions))
      (test "the fused update gives the same parameter bit for bit" (car plain) (car all))
      (test "and the same loss" (cadr plain) (cadr all)))
    (test "native without a backend that answers fuses nothing" 0 (stat (run 'native) 'fusions))
    (parameterize ((segop-backends (cons stand-in (segop-backends))))
      (let ((plain (run #t)) (native (run 'native)))
        (test "a backend that runs fused maps but asks for no class: the default policy fuses nothing"
              0 (stat plain 'fusions))
        (test-assert "native fuses within the update's part" (> (stat native 'part-fusions) 0))
        (test "and only there" (stat native 'part-fusions) (stat native 'fusions))
        (test "with the same parameter bit for bit" (car plain) (car native))
        (let ((whole (parameterize ((segop-fusion 'native)) (run #t))))
          (test-assert "the policy native for the whole program fuses outside the part too"
            (and (> (stat whole 'fusions) 0) (= 0 (stat whole 'part-fusions))))
          (test "with the same parameter bit for bit" (car plain) (car whole)))))
    (parameterize ((segop-fusion #f))
      (let ((r (run 'all)))
        (test-assert "under the policy #f the part's own policy still fuses the part"
          (and (> (stat r 'part-fusions) 0) (= (stat r 'part-fusions) (stat r 'fusions))))))
    (parameterize ((segop-fusion 'all))
      (let ((outer (run #t)) (both (run 'native)))
        (test-assert "under the policy all the rest of the program fuses too" (> (stat outer 'fusions) (stat outer 'part-fusions)))
        (test "and a part policy changes no fusion" (stat outer 'fusions) (stat both 'fusions))))
    (test-assert "update-fusion must be #t, all or native"
      (fails-with? "update-fusion must be" (lambda () (make #f))))
    (test-assert "ssa-program-extend checks its policy"
      (fails-with? "the fusion policy must be"
                   (lambda () (ssa-program-extend (morphism-to-ssa (am:make-var x #f)) (list x) '() '() 'some))))))

(test-exit)
