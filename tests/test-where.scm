;;; test-where.scm
;;;
;;; Tests for element-wise selection (morph-where) and the minimum,
;;; maximum and clamp built on it: values with broadcasting, exactness for
;;; infinities and NaNs, dtypes, gradients through ssa-vjp and the tape,
;;; replay, and rank-0 arguments broadcast in compiled functions.

(import scheme (chicken base) (chicken format) (chicken condition)
        test
        (only srfi-1 iota list-tabulate)
        srfi-4
        datatype
        array-morphisms-core
        array-morphisms-basic-ops
        array-morphisms-realization
        (prefix array-morphisms-grad am:)
        array-morphisms-ssa
        array-morphisms-function)

(define (w-arr lst shape) (morph-from-list (map exact->inexact lst) (list->vector shape) 'f64))

(define (w-list m)
  (cases array-morphism (realize m)
    (concrete-array (data shape strides offset dtype alloc-id batch-axis)
      (map (lambda (i)
             (typed-vector-ref data dtype
                               (multi-to-linear-index (linear-to-multi-index i shape) strides offset)))
           (iota (shape-size shape))))
    (else (error 'w-list "not concrete" m))))

(define (same-bits? x y)
  ;; eqv? on flonums tells -0.0 from 0.0; NaNs compare equal to NaNs.
  (or (eqv? x y) (and (flonum? x) (flonum? y) (not (= x x)) (not (= y y)))))

(define (all-same? xs ys) (and (= (length xs) (length ys)) (every2 same-bits? xs ys)))
(define (every2 p xs ys) (or (null? xs) (and (p (car xs) (car ys)) (every2 p (cdr xs) (cdr ys)))))

(define +inf (/ 1.0 0.0))
(define -inf (/ -1.0 0.0))
(define nan (/ 0.0 0.0))

(test-begin "selection")

(test-group "morph-where"
  (let ((c (w-arr '(1 0 2 0) '(4)))
        (a (w-arr '(10 20 30 40) '(4)))
        (b (w-arr '(-1 -2 -3 -4) '(4))))
    (test "a where c is not zero, else b" '(10.0 -2.0 30.0 -4.0) (w-list (morph-where c a b))))
  (test "c, a and b broadcast together" '(5.0 6.0 7.0 -1.0 -1.0 -1.0)
        (w-list (morph-where (w-arr '(1 0) '(2 1)) (w-arr '(5 6 7) '(1 3)) (w-arr '(-1) '(1)))))
  (test "the shape is the broadcast shape" #(3 2)
        (morph-shape (morph-where (w-arr '(1 0) '(1 2)) (w-arr '(5 6 7) '(3 1)) (w-arr '(-1) '(1)))))
  (test-assert "infinities, NaNs and -0.0 are copied exactly"
               (all-same? (list +inf -0.0 nan -inf)
                          (w-list (morph-where (w-arr '(1 0 1 0) '(4))
                                               (morph-from-list (list +inf 1.0 nan 1.0) #(4) 'f64)
                                               (morph-from-list (list 2.0 -0.0 2.0 -inf) #(4) 'f64)))))
  (test "a NaN condition selects a" '(7.0)
        (w-list (morph-where (morph-from-list (list nan) #(1) 'f64) (w-arr '(7) '(1)) (w-arr '(8) '(1)))))
  (test "the dtype is the promoted dtype of a and b" 'f64
        (morph-dtype (morph-where (w-arr '(1) '(1)) (morph-from-list '(1.0) #(1) 'f32) (w-arr '(2) '(1)))))
  (test "an f32 selection stays f32" 'f32
        (morph-dtype (morph-where (w-arr '(1) '(1)) (morph-from-list '(1.0) #(1) 'f32)
                                  (morph-from-list '(2.0) #(1) 'f32)))))

(test-group "minimum, maximum and clamp"
  (let ((a (w-arr '(1 5 3 -2) '(4))) (b (w-arr '(2 4 3 -3) '(4))))
    (test "maximum" '(2.0 5.0 3.0 -2.0) (w-list (morph-max a b)))
    (test "minimum" '(1.0 4.0 3.0 -3.0) (w-list (morph-min a b)))
    (test "clamp" '(0.0 2.0 1.0 2.0)
          (w-list (morph-clamp (w-arr '(-1 2 1 9) '(4)) (w-arr '(0) '(1)) (w-arr '(2) '(1)))))))

(test-group "gradients"
  ;; loss = sum(where(c, a, b) * w): da = c ? w : 0, db = c ? 0 : w.
  (let* ((c0 (w-arr '(1 0 1 0 0 1) '(2 3)))
         (a0 (w-arr '(1 2 3 4 5 6) '(2 3)))
         (b0 (w-arr '(-1 -2 -3) '(3)))
         (w0 (w-arr '(0.5 1.5 2.5 3.5 4.5 5.5) '(2 3)))
         (f (make-ssa-function
             (lambda (args)
               (let ((get (lambda (n) (cdr (assq n args)))))
                 `((loss . ,(am:var-sum (am:var* (am:var-where (am:var-value (get 'c)) (get 'a) (get 'b))
                                                 (get 'w)))))))
             wrt: '(a b) scalar-output: 'loss name: 'sel))
         (call (lambda ()
                 (let-values (((o g) (ssa-function-call f `((c . ,c0) (a . ,a0) (b . ,b0) (w . ,w0)) copy?: #t)))
                   (list (w-list (cdr (assq 'loss o))) (w-list (cdr (assq 'a g))) (w-list (cdr (assq 'b g))))))))
    (let ((first (call)) (replay1 (call)) (replay2 (call)))
      ;; Rows of where(c, a, b): (1 -2 3) and (-1 -2 6).
      (test "the loss" (list (+ 0.5 -3.0 7.5 -3.5 -9.0 33.0)) (car first))
      (test "the gradient goes to a where c is not zero" '(0.5 0.0 2.5 0.0 0.0 5.5) (cadr first))
      (test "and to b, summed over the broadcast rows, where c is zero" '(3.5 6.0 0.0) (caddr first))
      (test "replays give the same results" (list first first) (list replay1 replay2))))
  (let* ((c (w-arr '(1 0) '(2)))
         (a (am:make-var (w-arr '(3 4) '(2)) #t))
         (b (am:make-var (w-arr '(5 6) '(2)) #t))
         (loss (am:var-sum (am:var-where c a b))))
    (am:backward! loss)
    (test "the tape's gradient for a" '(1.0 0.0) (w-list (am:var-grad a)))
    (test "and for b" '(0.0 1.0) (w-list (am:var-grad b))))
  (let* ((x (am:make-var (w-arr '(-1 2 1 9) '(4)) #t))
         (loss (am:var-sum (am:var-clamp x (am:make-var (w-arr '(0) '(1)) #f) (am:make-var (w-arr '(2) '(1)) #f)))))
    (am:backward! loss)
    (test "clamp passes the gradient only where x is in range" '(0.0 1.0 1.0 0.0)
          (w-list (am:var-grad x)))))

(test-group "rank-0 arguments"
  (let* ((f (make-ssa-function
             (lambda (args)
               (let ((x (cdr (assq 'x args))) (t (cdr (assq 't args))))
                 `((y . ,(am:var+ x t))
                   (z . ,(am:var-where (morph> (am:var-value x) (am:var-value t)) x t)))))
             name: 'rank0))
         (t0 (make-morphism (f64vector 2.5) '() 'f64))
         (x0 (w-arr '(1 2 3 4) '(4))))
    (let-values (((o g) (ssa-function-call f `((x . ,x0) (t . ,t0)) copy?: #t)))
      (test "a rank-0 argument broadcasts in an addition" '(3.5 4.5 5.5 6.5) (w-list (cdr (assq 'y o))))
      (test "and in a selection" '(2.5 2.5 3.0 4.0) (w-list (cdr (assq 'z o)))))
    (ssa-function-call f `((x . ,x0) (t . ,t0)))
    (let-values (((o g) (ssa-function-call f `((x . ,x0) (t . ,(make-morphism (f64vector 0.0) '() 'f64))) copy?: #t)))
      (test "a new rank-0 value is used on replay" '(1.0 2.0 3.0 4.0) (w-list (cdr (assq 'y o)))))))

(test-end "selection")
