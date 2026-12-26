;;; test-dry-trace.scm
;;;
;;; Tests for dry traces: a trace that records allocations without
;;; computing must give the same buffer pool and replay plan as a
;;; computing trace, and the replays of both must give the same values.

(import scheme (chicken base) (chicken format) (chicken string) (chicken io)
        test
        (only srfi-1 iota every list-tabulate filter make-list)
        srfi-4
        datatype
        array-morphisms-core
        array-morphisms-basic-ops
        array-morphisms-structural-ops
        array-morphisms-realization
        array-morphisms-context
        (only array-morphisms-blas-exec morph-batch-matmul)
        (prefix array-morphisms-grad am:)
        array-morphisms-ssa
        array-morphisms-function)

;;;; ============================================================
;;;; Helpers
;;;; ============================================================

(define (dt-arr lst shape #!optional (dtype 'f64))
  (morph-from-list (map exact->inexact lst) (list->vector shape) dtype))

(define (dt-seq n scale offset)
  (list-tabulate n (lambda (i) (+ offset (* scale (sin (+ 1.0 (* 0.7 i))))))))

(define (dt-values m)
  ;; The elements of concrete array m in row-major order.
  (cases array-morphism m
    (concrete-array (data shape strides offset dtype alloc-id batch-axis)
      (map (lambda (i)
             (typed-vector-ref data dtype
                               (multi-to-linear-index (linear-to-multi-index i shape)
                                                      strides offset)))
           (iota (shape-size shape))))
    (else (error "dt-values: not concrete"))))

(define (dt-result-values outputs grads)
  ;; Every output and gradient, by name, as lists of elements.
  (map (lambda (p) (cons (car p) (if (concrete-array? (cdr p)) (dt-values (cdr p)) (cdr p))))
       (append outputs grads)))

(define (dt-close? a b tol)
  (and (= (length a) (length b))
       (every (lambda (x y)
                (and (equal? (car x) (car y))
                     (every (lambda (u v) (<= (abs (- u v)) (* tol (max 1.0 (abs u) (abs v)))))
                            (cdr x) (cdr y))))
              a b)))

(define (dt-trace-kind f)
  (cdr (assq 'trace (car (ssa-function-stats f)))))

;; Runs a function made by (make) twice with a computing trace and twice
;; with a dry one, and checks: the dry trace is used; plans, pools and
;; context statistics are the same; the replays give bit-identical values;
;; the computing trace's own values are within tol of them.
(define (check-dry-trace label make bindings #!key (tol 1e-12) (fusion #t))
  (parameterize ((segop-fusion fusion))
    (let* ((fc (make))
           (fd (make))
           (run (lambda (f)
                  (let-values (((outs grads) (ssa-function-call f bindings copy?: #t)))
                    (dt-result-values outs grads))))
           (c1 (parameterize ((dry-trace #f)) (run fc)))
           (c2 (parameterize ((dry-trace #f)) (run fc)))
           (d1 (parameterize ((dry-trace 'always)) (run fd)))
           (d2 (parameterize ((dry-trace 'always)) (run fd)))
           (sc (ssa-function-plan-summary fc bindings))
           (sd (ssa-function-plan-summary fd bindings))
           (entry (lambda (s k) (cdr (assq k s)))))
      (test-group label
        (test "the computing function traced computing" 'computing (dt-trace-kind fc))
        (test "the dry function traced dry" 'dry (dt-trace-kind fd))
        (test "same replay plan" (entry sc 'plan) (entry sd 'plan))
        (test "same output specs" (entry sc 'outputs) (entry sd 'outputs))
        (test "same buffer pool"
              (map (lambda (k) (entry sc k)) '(buffer-dtypes buffer-sizes assignment))
              (map (lambda (k) (entry sd k)) '(buffer-dtypes buffer-sizes assignment)))
        (test "same context statistics" (entry sc 'memory) (entry sd 'memory))
        (test-assert "first dry call equals the replay of the computing function" (equal? d1 c2))
        (test-assert "second calls are equal" (equal? d2 c2))
        (test-assert "the computing trace is close to the replays" (dt-close? c1 c2 tol))))))

(define (dt-arg args name) (cdr (assq name args)))

;;;; ============================================================
;;;; Programs
;;;; ============================================================

(define (regression-build args)
  (let* ((x (dt-arg args 'x)) (w (dt-arg args 'w)) (b (dt-arg args 'b)) (y (dt-arg args 'y))
         (pred (am:var+ (am:var-matmul x w) b))
         (d (am:var- pred y)))
    `((loss . ,(am:var-mean (am:var* d d)))
      (pred . ,pred))))

(define (regression-bindings dtype)
  `((x . ,(dt-arr (dt-seq 64 1.0 0.0) '(16 4) dtype))
    (w . ,(dt-arr (dt-seq 4 0.5 0.1) '(4 1) dtype))
    (b . ,(dt-arr '(0.25) '(1) dtype))
    (y . ,(dt-arr (dt-seq 16 2.0 -0.5) '(16 1) dtype))))

(define (mlp-build args)
  ;; A two-layer network with a log-sum-exp loss over the classes.
  (let* ((x (dt-arg args 'x)) (w1 (dt-arg args 'w1)) (w2 (dt-arg args 'w2))
         (h (am:var-tanh (am:var-matmul x w1)))
         (logits (am:var-matmul h w2))
         (m (am:var-stop-gradient (am:var-reshape (am:var-mean logits '(1)) '(8 1))))
         (z (am:var- logits m))
         (lse (am:var-log (am:var-sum (am:var-exp z) '(1) #t))))
    `((loss . ,(am:var-mean (am:var- lse z)))
      (hidden-t . ,(am:var-transpose h '(1 0))))))

(define mlp-bindings
  `((x . ,(dt-arr (dt-seq 40 1.0 0.0) '(8 5)))
    (w1 . ,(dt-arr (dt-seq 30 0.4 0.0) '(5 6)))
    (w2 . ,(dt-arr (dt-seq 18 0.3 0.05) '(6 3)))))

(define (attention-build args)
  ;; Scores, a softmax over the keys and the weighted values, forward only.
  (let* ((q (am:var-value (dt-arg args 'q))) (k (am:var-value (dt-arg args 'k)))
         (v (am:var-value (dt-arg args 'v)))
         (s (morph* (morph-batch-matmul q (morph-transpose k '(0 2 1)))
                    (morph-from-list '(0.35) '#(1) 'f64)))
         (e (morph-exp (morph- s (morph-reduce 'max s '(2) #t))))
         (p (morph/ e (morph-reduce 'sum e '(2) #t))))
    `((out . ,(morph-batch-matmul p v)))))

(define attention-bindings
  `((q . ,(dt-arr (dt-seq 48 1.0 0.0) '(2 4 6)))
    (k . ,(dt-arr (dt-seq 48 0.8 0.1) '(2 4 6)))
    (v . ,(dt-arr (dt-seq 48 0.6 -0.2) '(2 4 6)))))

(define (scan-gather-build args)
  ;; A running sum, a gather by an index argument and a reduction by index.
  (let* ((x (dt-arg args 'x)) (idx (dt-arg args 'idx))
         (c (am:var-scan 'sum (am:var-tanh x) 1))
         (g (am:var-gather c (am:var-value idx) axis: 1))
         (r (am:var-reduce-by-index '+ (am:var* x x) (am:var-value idx) g axis: 1)))
    `((loss . ,(am:var-sum (am:var* r r)))
      (scanned . ,c))))

(define scan-gather-bindings
  `((x . ,(dt-arr (dt-seq 24 1.0 0.0) '(4 6)))
    (idx . ,(morph-from-list '(5 0 2 2 1 3) '#(6) 's32))))

(define (ode-step-build args)
  ;; One fourth-order Runge-Kutta step of dy/dt = -k y + a sin(y).
  (let* ((y (dt-arg args 'y)) (k (dt-arg args 'k)) (a (dt-arg args 'a))
         (h (am:make-var (dt-arr '(0.05) '(1)) #f))
         (half (am:make-var (dt-arr '(0.5) '(1)) #f))
         (sixth (am:make-var (dt-arr '(0.16666666666666666) '(1)) #f))
         (two (am:make-var (dt-arr '(2.0) '(1)) #f))
         (rhs (lambda (y) (am:var+ (am:var-negate (am:var* k y)) (am:var* a (am:var-sin y)))))
         (k1 (rhs y))
         (k2 (rhs (am:var+ y (am:var* (am:var* half h) k1))))
         (k3 (rhs (am:var+ y (am:var* (am:var* half h) k2))))
         (k4 (rhs (am:var+ y (am:var* h k3))))
         (y1 (am:var+ y (am:var* (am:var* h sixth)
                                 (am:var+ (am:var+ k1 (am:var* two k2))
                                          (am:var+ (am:var* two k3) k4))))))
    `((loss . ,(am:var-sum (am:var* y1 y1)))
      (y1 . ,y1))))

(define ode-bindings
  `((y . ,(dt-arr (dt-seq 32 1.0 0.3) '(32)))
    (k . ,(dt-arr (dt-seq 32 0.2 0.5) '(32)))
    (a . ,(dt-arr '(0.7) '(1)))))

;; A conv2d-fwd node as nanograd's var-conv2d builds it: x is [N,C,H,W] or
;; [N,H,W,C], wt [C*KH*KW, CO], b [CO]; the output is [N*OH*OW, CO].
(define (dt-conv x wt b k s p layout)
  (let* ((xm (am:var-value x)) (xs (morph-shape xm)) (nhwc? (eq? layout 'nhwc))
         (N (vector-ref xs 0))
         (H (vector-ref xs (if nhwc? 1 2))) (W (vector-ref xs (if nhwc? 2 3)))
         (out (lambda (n k s p) (+ 1 (quotient (+ n (* 2 p) (- k)) s))))
         (OH (out H (car k) (car s) (car p))) (OW (out W (cadr k) (cadr s) (cadr p)))
         (CO (vector-ref (morph-shape (am:var-value wt)) 1))
         (y (am:make-var
             (morphism-expr (gensym 'conv2d-) 'conv2d-fwd
                            (list xm (am:var-value wt) (am:var-value b))
                            (lambda (i) i) (vector (* N OH OW) CO) (morph-dtype xm)
                            `((kernel-size . ,k) (stride . ,s) (padding . ,p)
                              (spatial-output . (,OH ,OW))
                              ,@(if nhwc? '((layout . nhwc)) '()))
                            0)
             #t)))
    (am:morph-variable-parents-set! y (list x wt b))
    y))

(define (cnn-build layout)
  ;; Two convolutions with ReLU, the second with stride 2 so that its
  ;; windows overlap unevenly, and a loss that weights every output.  The
  ;; second convolution's gradient with respect to its input adds three or
  ;; more terms for most pixels, so the order of the additions shows in f32.
  (lambda (args)
    (let* ((x (dt-arg args 'x))
           (nhwc? (eq? layout 'nhwc))
           (h1 (am:var-relu (dt-conv x (dt-arg args 'w1) (dt-arg args 'b1)
                                     '(3 3) '(1 1) '(1 1) layout)))
           ;; [N*8*8, 4] back to an image of 4 channels.
           (img (if nhwc?
                    (am:var-reshape h1 '(2 8 8 4))
                    (am:var-transpose (am:var-reshape h1 '(2 8 8 4)) '(0 3 1 2))))
           (h2 (am:var-relu (dt-conv img (dt-arg args 'w2) (dt-arg args 'b2)
                                     '(3 3) '(2 2) '(1 1) layout)))
           (r (dt-arg args 'r)))
      `((loss . ,(am:var-mean (am:var* h2 r)))))))

(define (cnn-bindings layout dtype)
  `((x . ,(dt-arr (dt-seq 256 1.0 0.0) (if (eq? layout 'nhwc) '(2 8 8 2) '(2 2 8 8)) dtype))
    (w1 . ,(dt-arr (dt-seq 72 0.4 0.05) '(18 4) dtype))
    (b1 . ,(dt-arr (dt-seq 4 0.1 0.2) '(4) dtype))
    (w2 . ,(dt-arr (dt-seq 216 0.3 -0.02) '(36 6) dtype))
    (b2 . ,(dt-arr (dt-seq 6 0.1 0.1) '(6) dtype))
    (r . ,(dt-arr (dt-seq 192 1.3 0.4) '(32 6) dtype))))

;;;; ============================================================
;;;; Tests
;;;; ============================================================

(test-group "dry traces"

  (test-group "contexts"
    (let* ((x (dt-arr (dt-seq 12 1.0 0.0) '(3 4)))
           (m (morph-exp (morph+ x x)))
           (computing (make-morphism-context))
           (dry (make-morphism-context)))
      (context-dry-set! dry #t)
      (test "a new context is not dry" #f (context-dry? computing))
      (test "context-dry-set! makes it dry" #t (context-dry? dry))
      (let ((rc (realize/ctx computing m)) (rd (realize/ctx dry m)))
        (test "a dry trace returns zeros" (make-list 12 0.0) (dt-values rd))
        (finalize-context! computing)
        (finalize-context! dry)
        (reset-context! computing)
        (reset-context! dry)
        (test "the same allocations" (context-stats computing) (context-stats dry))
        (test "the replay after a dry trace computes"
              (dt-values (realize/ctx computing m)) (dt-values (realize/ctx dry m))))
      (test-error "context-dry-set! needs trace mode" (context-dry-set! dry #f))))

  (test-group "dry-trace parameter"
    (test "the default is #t" #t (dry-trace))
    (test-assert "plans differ between fusion policies"
      (let ((plan (lambda (fusion)
                    (parameterize ((segop-fusion fusion))
                      (let ((f (make-ssa-function mlp-build wrt: '(w1 w2) scalar-output: 'loss)))
                        (ssa-function-call f mlp-bindings)
                        (ssa-function-call f mlp-bindings)
                        (cdr (assq 'plan (ssa-function-plan-summary f mlp-bindings))))))))
        (not (equal? (plan #t) (plan 'all)))))
    (test-error "other values are refused" (parameterize ((dry-trace 'sometimes)) #t))
    (let ((f (make-ssa-function regression-build wrt: '(w b) scalar-output: 'loss)))
      (ssa-function-call f (regression-bindings 'f64))
      (test "a host call under the default traces computing" 'computing (dt-trace-kind f))))

  (check-dry-trace "linear regression, f64"
                   (lambda () (make-ssa-function regression-build wrt: '(w b) scalar-output: 'loss))
                   (regression-bindings 'f64))
  (check-dry-trace "linear regression, f32"
                   (lambda () (make-ssa-function regression-build wrt: '(w b) scalar-output: 'loss))
                   (regression-bindings 'f32) tol: 1e-5)
  (check-dry-trace "linear regression, fused"
                   (lambda () (make-ssa-function regression-build wrt: '(w b) scalar-output: 'loss))
                   (regression-bindings 'f64) fusion: 'all)
  (check-dry-trace "two-layer network with a transposed output"
                   (lambda () (make-ssa-function mlp-build wrt: '(w1 w2) scalar-output: 'loss))
                   mlp-bindings)
  (check-dry-trace "two-layer network, fused"
                   (lambda () (make-ssa-function mlp-build wrt: '(w1 w2) scalar-output: 'loss))
                   mlp-bindings fusion: 'all)
  (check-dry-trace "attention with batched products"
                   (lambda () (make-ssa-function attention-build))
                   attention-bindings)
  (check-dry-trace "scan, gather and reduction by index"
                   (lambda () (make-ssa-function scan-gather-build wrt: '(x) scalar-output: 'loss))
                   scan-gather-bindings)
  (check-dry-trace "Runge-Kutta step"
                   (lambda () (make-ssa-function ode-step-build wrt: '(y k a) scalar-output: 'loss))
                   ode-bindings)
  (check-dry-trace "Runge-Kutta step, fused"
                   (lambda () (make-ssa-function ode-step-build wrt: '(y k a) scalar-output: 'loss))
                   ode-bindings fusion: 'all)

  ;; A computing trace runs each convolution with the executor its replay
  ;; runs, so the trace's values equal the replay's bit for bit.
  (for-each
   (lambda (layout)
     (for-each
      (lambda (dtype)
        (check-dry-trace (sprintf "convolutions, ~a, ~a" layout dtype)
                         (lambda () (make-ssa-function (cnn-build layout) wrt: '(w1 b1 w2 b2)
                                                       scalar-output: 'loss))
                         (cnn-bindings layout dtype) tol: 0.0))
      '(f32 f64)))
   '(nchw nhwc))

  (test-group "ssa-function-prepare!"
    (let* ((bindings (regression-bindings 'f64))
           (make (lambda () (make-ssa-function regression-build wrt: '(w b) scalar-output: 'loss)))
           (run (lambda (f)
                  (let-values (((outs grads) (ssa-function-call f bindings copy?: #t)))
                    (dt-result-values outs grads))))
           (reference (let ((f (make))) (run f) (run f)))
           (f (make))
           (stats (ssa-function-prepare! f bindings)))
      (test "the trace is dry" 'dry (cdr (assq 'trace stats)))
      (test "no call has run" 0 (cdr (assq 'calls stats)))
      (test-assert "the specialization has its plan's buffers"
        (assq 'buffers (cdr (assq 'memory stats))))
      (test-assert "preparing again changes nothing"
        (equal? (cdr (assq 'trace-ms stats))
                (cdr (assq 'trace-ms (ssa-function-prepare! f bindings)))))
      (test-assert "the first call replays and gives the replayed values"
        (equal? (run f) reference))
      (test "with dry-trace #f the trace computes" 'computing
            (cdr (assq 'trace (parameterize ((dry-trace #f))
                                (ssa-function-prepare! (make) bindings)))))))

  (test-group "ssa-function-memory"
    (let* ((bindings (regression-bindings 'f64))
           (f (make-ssa-function regression-build wrt: '(w b) scalar-output: 'loss))
           (m (ssa-function-memory f bindings))
           (stats (car (ssa-function-stats f)))
           (memory (cdr (assq 'memory stats))))
      (test "the bytes are the pool's" (cdr (assq 'bytes memory)) (cdr (assq 'bytes m)))
      (test "the buffers are the pool's" (cdr (assq 'buffers memory)) (cdr (assq 'buffers m)))
      (test-assert "the largest buffer is one of them"
        (<= 0 (cdr (assq 'largest m)) (cdr (assq 'bytes m))))
      (test-assert "the largest buffer is not empty" (> (cdr (assq 'largest m)) 0))
      (test "it prepared the specialization dry" 'dry (cdr (assq 'trace stats)))
      (test "no call has run" 0 (cdr (assq 'calls stats)))
      (test "with dry-trace #f the estimate still traces dry" 'dry
            (let ((g (make-ssa-function regression-build wrt: '(w b) scalar-output: 'loss)))
              (parameterize ((dry-trace #f)) (ssa-function-memory g bindings))
              (cdr (assq 'trace (car (ssa-function-stats g))))))
      (test "asking again gives the same answer" m (ssa-function-memory f bindings))))

  (test-group "memory"
    ;; A dry trace over large arrays commits no memory for its buffers.
    (define (rss-kb)
      (let ((line (find-line "/proc/self/status" "VmRSS:")))
        (and line (string->number (cadr (string-split line))))))
    (define (find-line file prefix)
      (call-with-input-file file
        (lambda (port)
          (let loop ()
            (let ((l (read-line port)))
              (cond ((eof-object? l) #f)
                    ((substring=? l prefix) l)
                    (else (loop))))))))
    (let* ((n (* 4 1024 1024))
           (x (make-morphism (allocate-uncommitted-typed-vector 'f64 n) (list n) 'f64))
           (m (morph-sqrt (morph* (morph-exp x) (morph+ x x))))
           (ctx (make-morphism-context)))
      (context-dry-set! ctx #t)
      (let* ((before (rss-kb))
             (r (realize/ctx ctx m))
             (after (rss-kb)))
        (test "four buffers of 32 MB recorded" 4 (cdr (assq 'allocations (context-stats ctx))))
        (test-assert (sprintf "resident memory grew by less than 8 MB (~a kB)" (- after before))
                     (< (- after before) 8192))
        (test "the result has the expression's shape" (vector n) (morph-shape r))))))
