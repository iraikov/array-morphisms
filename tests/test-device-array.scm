;;; test-device-array.scm
;;;
;;; Tests for device arrays (array-morphisms-device-array) on the host
;;; device and on a stand-in device, and for compiled SSA functions called
;;; with device arrays: kept, fetched and donated outputs, calls that do
;;; not wait, observed outputs, and the errors and checks of bindings.

(import scheme (chicken base) (chicken format) (chicken condition) (chicken string) (chicken sort)
        test
        (only srfi-1 iota every list-tabulate filter find)
        (only srfi-69 hash-table-set!)
        srfi-4
        datatype
        yasos
        array-morphisms-core
        array-morphisms-basic-ops
        array-morphisms-realization
        (prefix array-morphisms-grad am:)
        array-morphisms-ssa
        array-morphisms-function
        (only array-morphisms-segop make-device-backend current-device-backend call-request?
              call-request-function call-request-call call-request-bindings call-request-keep
              call-request-fetch call-request-donations call-request-wait? call-request-loop
              device-loop-until device-loop-limit device-loop-estimate device-loop-start device-loop-form-set!
              device-loop-iterations-set!)
        array-morphisms-device-array)

;;;; ============================================================
;;;; Helpers
;;;; ============================================================

(define (da-arr lst shape) (morph-from-list (map exact->inexact lst) (list->vector shape) 'f64))

(define (da-seq n scale) (list-tabulate n (lambda (i) (* scale (sin (+ 1.0 (* 0.7 i)))))))

(define (da-list m)
  (cases array-morphism (realize m)
    (concrete-array (data shape strides offset dtype alloc-id batch-axis)
      (map (lambda (i)
             (exact->inexact
              (typed-vector-ref data dtype
                                (multi-to-linear-index (linear-to-multi-index i shape) strides offset))))
           (iota (shape-size shape))))
    (else (error 'da-list "not concrete" m))))

(define (value-list v)
  (cond ((device-array? v) (da-list (device-get v)))
        ((array-future? v) (da-list (future-value v)))
        (else (da-list v))))

(define (error-of thunk)
  "The condition thunk signals, or #f."
  (handle-exceptions exn exn (thunk) #f))

(define (message-of exn) (get-condition-property exn 'exn 'message ""))

(define (sort-names names)
  (sort names (lambda (a b) (string<? (symbol->string a) (symbol->string b)))))

(define (find-entry name table)
  (find (lambda (e) (eq? (cdr (assq 'argument e)) name)) table))

(define (plain-message? m)
  (and (string? m) (not (substring-index "cid-" m)) (not (substring-index "#<" m))))

;; A stand-in device, distinct from the host, whose storage are host
;; arrays of its own.  It counts the downloads of its arrays and keeps the
;; storage released to it.
(define mock-downloads 0)
(define mock-released '())

(define mock-device
  (object
   ((device? self) #t)
   ((device-name self) "mock")
   ((device-storage-upload self arr) (copy-concrete-array arr))
   ((device-storage-zeros self shape dtype)
    (device-get (device-zeros (host-device) shape dtype)))
   ((device-storage-download self storage shape dtype into)
    (set! mock-downloads (+ mock-downloads 1))
    (if into (copy-concrete-array-into storage into) (copy-concrete-array storage)))
   ((device-storage-download-async self storage shape dtype)
    (set! mock-downloads (+ mock-downloads 1))
    (let ((a (copy-concrete-array storage)))
      (make-array-future self (lambda () #t) (lambda () a) "a copy from the stand-in device")))
   ((device-storage-copy self storage shape dtype) (copy-concrete-array storage))
   ((device-storage-release! self storage) (set! mock-released (cons storage mock-released)))))

(define x0 (da-arr (da-seq 6 1.0) '(2 3)))
(define w0 (da-arr (da-seq 12 0.5) '(3 4)))

;; y = relu(x w), z = x + 1, and the sum of y as the loss.
(define (make-f . keys)
  (apply make-ssa-function
         (lambda (args)
           (let* ((x (cdr (assq 'x args))) (w (cdr (assq 'w args)))
                  (y (am:var-relu (am:var-matmul x w))))
             `((loss . ,(am:var-sum y)) (y . ,y)
               (z . ,(am:var+ x (am:make-var (da-arr '(1 1 1 1 1 1) '(2 3)) #f))))))
         name: 'f
         keys))

;;;; ============================================================
;;;; Device arrays
;;;; ============================================================

(test-begin "device arrays")

(test-group "device arrays on the host device"
  (let ((x (device-put x0 (host-device) label: "batch")))
    (test-assert "a device array is made" (device-array? x))
    (test "its shape and dtype" '((2 3) f64) (list (device-array-shape x) (device-array-dtype x)))
    (test-assert "it is on the host device" (host-device? (device-array-device x)))
    (test-assert "it is ready" (ready? x))
    (test "device-get returns its contents" (da-list x0) (value-list x))
    (test "its description gives dtype, shape, device and history"
          "f64 (2 3) on host, put on the device with label \"batch\"." (device-array-describe x))
    (let* ((v (make-f64vector 6 0.0)) (got (device-get x into: v)))
      (test "device-get into a vector" (da-list x0) (f64vector->list v)))
    (let ((fut (device-get-async x)))
      (test-assert "an array future" (array-future? fut))
      (test "its value" (da-list x0) (da-list (future-value fut)))
      (test-assert "the same array each time" (eq? (future-value fut) (future-value fut))))
    (let ((c (device-copy x label: "ema")))
      (test "a copy has the same contents" (da-list x0) (value-list c))
      (test-assert "and its own history" (substring-index "copied with label \"ema\"" (device-array-describe c)))
      (device-array-free! x)
      (test "freeing the original leaves the copy" (da-list x0) (value-list c))
      (let ((e (error-of (lambda () (device-get x)))))
        (test "a freed array cannot be read" 'freed (and e (device-array-error-kind e)))
        (test-assert "and the message says so" (and e (substring-index "freed" (message-of e)))))))
  (test "zeros" '(0.0 0.0 0.0 0.0) (value-list (device-zeros (host-device) '(2 2) 'f64)))
  (test-assert "a completion is ready, and waiting returns it"
               (let ((c (completed-completion "test" (host-device)))) (and (ready? c) (eq? c (block-until-ready! c)))))
  (test-assert "device-put refuses what is not a host array"
               (error-of (lambda () (device-put 3 (host-device))))))

;;;; ============================================================
;;;; Calls with device arrays
;;;; ============================================================

(test-group "calls with device arrays"
  (let* ((f (make-f wrt: '(w) scalar-output: 'loss))
         (host-out (let-values (((o g) (ssa-function-call f `((x . ,x0) (w . ,w0)) copy?: #t)))
                     (list (da-list (cdr (assq 'y o))) (da-list (cdr (assq 'w g))))))
         (x (device-put x0 (host-device)))
         (w (device-put w0 (host-device))))
    (let-values (((o g) (ssa-function-call f `((x . ,x) (w . ,w)) keep: '(y) fetch: '(z))))
      (test "device arrays bound give the results of host arrays" host-out
            (list (value-list (cdr (assq 'y o))) (value-list (cdr (assq 'w g)))))
      (test-assert "a kept output is a device array" (device-array? (cdr (assq 'y o))))
      (test-assert "a fetched output is an array future" (array-future? (cdr (assq 'z o))))
      (test-assert "other outputs are host arrays" (concrete-array? (cdr (assq 'loss o))))
      (test-assert "a kept output's history names the output, the function and the call"
                   (substring-index (sprintf "output y of f call ~a" (ssa-function-calls f))
                                    (device-array-describe (cdr (assq 'y o)))))
      (test-assert "the bound device arrays are still live" (and (device-array-live? x) (device-array-live? w))))
    (let-values (((o g c) (ssa-function-call/async f `((x . ,x) (w . ,w)) fetch: '(loss))))
      (test-assert "a call that does not wait returns device arrays"
                   (every (lambda (e) (device-array? (cdr e))) (filter (lambda (e) (not (eq? (car e) 'loss))) o)))
      (test-assert "and futures for fetched outputs" (array-future? (cdr (assq 'loss o))))
      (test-assert "and device arrays for gradients" (device-array? (cdr (assq 'w g))))
      (test-assert "and a completion" (and (completion? c) (ready? c)))
      (test "the values are the same" host-out (list (value-list (cdr (assq 'y o))) (value-list (cdr (assq 'w g))))))
    (let-values (((o g) (ssa-function-call f `((x . ,x) (w . ,w)) keep-gradients: #t)))
      (test-assert "keep-gradients returns gradients as device arrays" (device-array? (cdr (assq 'w g))))
      (test-assert "their history names the argument"
                   (substring-index "the gradient for argument w of f call" (device-array-describe (cdr (assq 'w g))))))
    (test-assert "keep: names only outputs"
                 (error-of (lambda () (ssa-function-call f `((x . ,x) (w . ,w)) keep: '(nothing)))))))

(test-group "donation"
  (let* ((f (make-f donate: '((z . x))))
         (x (device-put x0 (host-device)))
         (w (device-put w0 (host-device))))
    (let-values (((o g) (ssa-function-call f `((x . ,x) (w . ,w)))))
      (test-assert "a donated output is a device array" (device-array? (cdr (assq 'z o))))
      (test "with the output's values" (map (lambda (v) (+ v 1.0)) (da-list x0)) (value-list (cdr (assq 'z o))))
      (test-assert "the argument's device array is consumed" (device-array-consumed? x))
      (test-assert "its history names the call and the argument"
                   (substring-index (sprintf "consumed by f call ~a (donated to argument x)" (ssa-function-calls f))
                                    (device-array-describe x)))
      (let ((e (error-of (lambda () (ssa-function-call f `((x . ,x) (w . ,w)))))))
        (test "calling again with it is an error" 'consumed (and e (device-array-error-kind e)))
        (test-assert "that names the argument and the call that consumed it"
                     (and e (substring-index "x was consumed by f call" (message-of e))
                          (substring-index "donated to argument x" (message-of e)))))
      (let ((e (error-of (lambda () (device-get x)))))
        (test-assert "reading it says how to keep the value"
                     (and e (substring-index "fetch:" (message-of e)))))
      ;; Threading: the donated output is the next call's argument.
      (let-values (((o2 g2) (ssa-function-call f `((x . ,(cdr (assq 'z o))) (w . ,w)))))
        (test "a donated output passed back as its argument" (map (lambda (v) (+ v 2.0)) (da-list x0))
              (value-list (cdr (assq 'z o2))))))
    (let-values (((o g) (ssa-function-call f `((x . ,x0) (w . ,w)))))
      (test-assert "a host array bound to a donated argument is not consumed, the output is still kept"
                   (device-array? (cdr (assq 'z o))))))
  (let ((e (error-of (lambda ()
                       (ssa-function-call (make-f donate: '((y . x))) `((x . ,x0) (w . ,w0)))))))
    (test "a donated output of another shape is refused" 'donation (and e (device-array-error-kind e)))
    (test-assert "and the message gives both shapes"
                 (and e (substring-index "output y (f64 (2 4)) is donated to argument x (f64 (2 3))" (message-of e)))))
  (test-assert "a donated output that is not an output is refused"
               (error-of (lambda () (ssa-function-call (make-f donate: '((q . x))) `((x . ,x0) (w . ,w0))))))
  (test-assert "an output donated to two arguments is refused when the function is made"
               (error-of (lambda () (make-f donate: '((z . x) (z . w))))))
  ;; On the host device, a donated output takes over the memory it was
  ;; computed in, and the donated argument's memory takes its place.
  (let* ((warnings '())
         (donation (lambda (f) (cdr (assq 'donation (car (ssa-function-stats f))))))
         (copied (lambda (f) (cdr (assq 'copied (donation f)))))
         (moved (lambda (f) (cdr (assq 'moved (donation f)))))
         (call (lambda (f bindings) (let-values (((o g) (ssa-function-call f bindings))) o)))
         (plus (lambda (k) (map (lambda (v) (+ v k)) (da-list x0)))))
    (parameterize ((ssa-function-warning-handler (lambda (f m) (set! warnings (cons m warnings)))))
      (let* ((f (make-f donate: '((z . x))))
             (w (device-put w0 (host-device)))
             ;; Each call's z, read before the next call consumes it.
             (zs (let loop ((x (device-put x0 (host-device))) (k 0) (acc '()))
                   (if (= k 3)
                       (reverse acc)
                       (let ((z (cdr (assq 'z (call f `((x . ,x) (w . ,w)))))))
                         (loop z (+ k 1) (cons (value-list z) acc)))))))
        (test "threaded donated outputs on the host device have the right values"
              (list (plus 1.0) (plus 2.0) (plus 3.0)) (begin zs))
        (test "after the first call, each call moves the donated output" 2 (moved f))
        (test "only the first call, which traces, copies it" '((first-call . 1)) (copied f))
        (test-assert "moving warns about nothing" (null? warnings)))
      ;; An output moved by one call keeps its values while later calls
      ;; compute into the memory of the arrays donated to them.
      (let* ((f (make-f donate: '((z . x))))
             (w (device-put w0 (host-device)))
             (outs (map (lambda (k) (cdr (assq 'z (call f `((x . ,(device-put x0 (host-device))) (w . ,w))))))
                        (iota 4)))
             (z2 (cadr outs)))
        (test "four calls, each with an array of its own: three moved after the first" 3 (moved f))
        (test "an output moved by an earlier call keeps its values" (plus 1.0) (value-list z2))
        (let ((z5 (cdr (assq 'z (call f `((x . ,(list-ref outs 3)) (w . ,w)))))))
          (test "and so do the later ones, one of them donated again"
                (list (plus 1.0) (plus 1.0) (plus 2.0))
                (map value-list (list z2 (caddr outs) z5)))))
      ;; A donated output that is the argument returned as it is.
      (let* ((f (make-ssa-function (lambda (args) `((z . ,(cdr (assq 'x args)))))
                                   donate: '((z . x)) name: 'pass))
             (o1 (call f `((x . ,(device-put x0 (host-device))))))
             (o2 (call f `((x . ,(cdr (assq 'z o1))))))
             (o3 (call f `((x . ,(cdr (assq 'z o2)))))))
        (test "an argument returned as it is has its values" (da-list x0) (value-list (cdr (assq 'z o3))))
        (test "it is copied, for the reason not-in-pool after the first call"
              '((first-call . 1) (not-in-pool . 2)) (copied f))
        (test "with one warning" 1 (length warnings))
        (test-assert "which names the function, the output and the argument, in plain words"
                     (let ((m (car warnings)))
                       (and (plain-message? m)
                            (substring-index "pass: output z is donated to argument x" m)
                            (substring-index "returned as it is" m)))))
      ;; Two outputs with the same values, one of them donated.
      (set! warnings '())
      (let* ((f (make-ssa-function
                 (lambda (args)
                   (let ((z (am:var+ (cdr (assq 'x args)) (am:make-var (da-arr '(1 1 1 1 1 1) '(2 3)) #f))))
                     `((z . ,z) (same . ,z))))
                 donate: '((z . x)) name: 'twice))
             (o1 (call f `((x . ,(device-put x0 (host-device))))))
             (o2 (call f `((x . ,(cdr (assq 'z o1)))))))
        (test "an output that has the values of another has the right values"
              (list (plus 2.0) (plus 2.0))
              (list (value-list (cdr (assq 'z o2))) (value-list (cdr (assq 'same o2)))))
        (test "it is copied, for the reason shared" '((first-call . 1) (shared . 1)) (copied f))
        (test-assert "with a warning that says why"
                     (and (= 1 (length warnings))
                          (plain-message? (car warnings))
                          (substring-index "another output or gradient" (car warnings)))))
      ;; A host array bound to the donated argument: the caller's choice.
      (set! warnings '())
      (let* ((f (make-f donate: '((z . x))))
             (o1 (call f `((x . ,x0) (w . ,w0))))
             (o2 (call f `((x . ,x0) (w . ,w0)))))
        (test "a host array bound to a donated argument gives a copy" (plus 1.0) (value-list (cdr (assq 'z o2))))
        (test "counted as host-argument" '((host-argument . 2)) (copied f))
        (test-assert "with no warning" (null? warnings))))))

(test-group "observed outputs"
  (let* ((f (make-ssa-function
             (lambda (args)
               (let* ((x (cdr (assq 'x args)))
                      (h (am:var-relu x)))
                 `((y . ,(am:var+ x x)) (h . ,(am:var* h h)))))
             name: 'g observe: '(h)))
         (plain (let-values (((o g) (ssa-function-call f `((x . ,x0)) copy?: #t))) o))
         (seen (let-values (((o g) (ssa-function-call f `((x . ,x0)) observe: '(h) copy?: #t))) o)))
    (test "a call that does not observe gets the other outputs" '(y) (map car plain))
    (test "a call that observes gets the observed output too" '(y h) (map car seen))
    (test "the other outputs are the same" (da-list (cdr (assq 'y plain))) (da-list (cdr (assq 'y seen))))
    (test "two specializations" 2 (length (ssa-function-specializations f)))
    (test-assert "observing an output not declared is refused"
                 (error-of (lambda () (ssa-function-call f `((x . ,x0)) observe: '(y)))))
    (test-assert "an observed output cannot be the loss"
                 (error-of (lambda () (make-ssa-function (lambda (a) a) observe: '(l) scalar-output: 'l wrt: '(x)))))))

(test-group "location errors"
  (let* ((f (make-f))
         (x (device-put x0 (host-device)))
         (w (device-put w0 (host-device) label: "init")))
    (device-array-consume! x 'other 7 'state)
    (device-array-free! w)
    (let ((e (error-of (lambda () (ssa-function-call f `((x . ,x) (w . ,w)))))))
      (test-assert "every problem of a call is in one error" (and e (device-array-error? e)))
      (test "one problem per argument" '(x w) (map problem-argument (device-array-error-problems e)))
      (test "the error names the function" 'f (device-array-error-function e))
      (test-assert "the message counts the arguments and names each"
                   (let ((m (message-of e)))
                     (and (substring-index "2 arguments cannot be used" m)
                          (substring-index "x was consumed by other call 7" m)
                          (substring-index "w was freed" m)
                          (plain-message? m))))))
  (let* ((f (make-f))
         (x (device-put x0 (host-device)))
         (w (device-put w0 mock-device label: "init")))
    (let ((e (error-of (lambda () (ssa-function-call f `((x . ,x) (w . ,w)))))))
      (test "arguments on two devices are refused" 'wrong-device (and e (device-array-error-kind e)))
      (test-assert "the message lists each argument with its device"
                   (let ((m (message-of e)))
                     (and (substring-index "several devices" m) (substring-index "x is on host" m)
                          (substring-index "w is on mock (put on the device with label \"init\")" m)))))
    (let ((e (error-of (lambda () (ssa-function-call f `((x . ,(device-put x0 mock-device)) (w . ,w)))))))
      (test "device arrays of a device no backend runs on are refused" 'no-backend
            (and e (device-array-error-kind e)))
      (test-assert "the message says why and what to do"
                   (let ((m (message-of e)))
                     (and (substring-index "no device backend registered for mock" m)
                          (substring-index "device-get makes a host array" m)))))))

(test-group "checking bindings"
  (let* ((f (make-f donate: '((z . x))))
         (x (device-put x0 (host-device)))
         (w (device-put w0 (host-device)))
         (calls (ssa-function-calls f))
         (table (ssa-function-check-bindings f `((x . ,x) (w . ,w))))
         (action (lambda (name) (cdr (assq 'action (find-entry name table))))))
    (test "a donated device array would be consumed, the other bound" '(consumed bound)
          (list (action 'x) (action 'w)))
    (test "nothing ran" calls (ssa-function-calls f))
    (test-assert "nothing was consumed" (device-array-live? x))
    (let ((t2 (ssa-function-check-bindings f `((x . ,x) (w . ,(device-put w0 mock-device))))))
      (test "arguments on two devices are rejected, with a reason" 'rejected
            (cdr (assq 'action (find-entry 'w t2))))
      (test-assert "each entry gives the device and the history"
                   (let ((e (find-entry 'w t2)))
                     (and (equal? "mock" (cdr (assq 'device e))) (string? (cdr (assq 'history e)))
                          (string? (cdr (assq 'reason e)))))))))

(test-group "loops"
  ;; Each iteration adds 1 to x and to the counter t, and sets done once t
  ;; reaches stop.
  (let* ((one (da-arr '(1) '(1)))
         (step (make-ssa-function
                (lambda (args)
                  (let* ((get (lambda (n) (cdr (assq n args))))
                         (t1 (am:var+ (get 't) (am:make-var one #f))))
                    `((x . ,(am:var+ (get 'x) (am:make-var (da-arr '(1 1 1) '(3)) #f)))
                      (t . ,t1)
                      (done . ,(am:make-var (morph>= (am:var-value t1) (am:var-value (get 'stop))) #f)))))
                name: 'step donate: '((x . x) (t . t) (done . done))))
         (start `((x . ,(da-arr '(0.5 1.5 2.5) '(3))) (t . ,(da-arr '(0) '(1)))
                  (done . ,(da-arr '(0) '(1))) (stop . ,(da-arr '(5) '(1)))))
         (count (lambda (o) (inexact->exact (car (value-list (cdr (assq 'loop-iterations o))))))))
    (let-values (((o c) (ssa-function-loop step start until: 'done max-steps: 100 fetch: '(t))))
      (test "the loop stops when until says so" 5 (count o))
      (test "the state after the last iteration" '(5.5 6.5 7.5) (value-list (cdr (assq 'x o))))
      (test-assert "a fetched output is an array future" (array-future? (cdr (assq 't o))))
      (test "its value" '(5.0) (value-list (cdr (assq 't o))))
      (test-assert "the outputs' history names the loop"
                   (substring-index "output x of a loop of step after 5 iterations" (device-array-describe (cdr (assq 'x o)))))
      (test-assert "and a completion" (ready? c))
      ;; done is computed in memory larger than its one element: it is
      ;; copied, either once at that memory's size and moved afterwards
      ;; (size), or at each call (larger-memory), and never warned about.
      (let* ((d (cdr (assq 'donation (car (ssa-function-stats (ssa-function-loop-function step 'done))))))
             (copied (cdr (assq 'copied d))))
        (test-assert "a donated output in larger memory is copied for the reason size or larger-memory"
                     (and (every (lambda (e) (memq (car e) '(host-argument first-call size larger-memory))) copied)
                          (<= (cdr (or (assq 'size copied) '(size . 0))) 1)))
        (test-assert "the other donated outputs move" (>= (cdr (assq 'moved d)) (* 2 4)))))
    (let-values (((o c) (ssa-function-loop step start until: 'done max-steps: 100 fetch: '(t))))
      (let-values (((o2 c2) (ssa-function-loop step `((x . ,(cdr (assq 'x o))) (t . ,(da-arr '(5) '(1)))
                                                      (done . ,(cdr (assq 'done o))) (stop . ,(da-arr '(5) '(1))))
                                               until: 'done max-steps: 100)))
        (test "a loop that starts stopped runs one iteration" 1 (count o2))
        (test "which leaves the state as it was (frozen)" '(5.5 6.5 7.5) (value-list (cdr (assq 'x o2))))
        (test "the counter too" '(5.0) (value-list (cdr (assq 't o2))))))
    (let-values (((o c) (ssa-function-loop step start steps: 3)))
      (test "steps: runs that many iterations" '(3 (3.5 4.5 5.5)) (list (count o) (value-list (cdr (assq 'x o))))))
    (let ((e (error-of (lambda () (ssa-function-loop step start until: 'done max-steps: 2)))))
      (test "reaching max-steps is an error" 'loop-limit (and e (device-array-error-kind e)))
      (test-assert "that names the function and the limit, and says how to stop instead"
                   (let ((m (message-of e))) (and (substring-index "step: the loop did not stop within 2 iterations" m)
                                                  (substring-index "on-limit: 'stop" m)))))
    (let-values (((o c) (ssa-function-loop step start until: 'done max-steps: 2 on-limit: 'stop)))
      (test "or with on-limit: 'stop the loop ends there" '(2 (2.5 3.5 4.5))
            (list (count o) (value-list (cdr (assq 'x o))))))
    (let ((e (error-of (lambda () (ssa-function-loop step start until: 'x2)))))
      (test-assert "until: must be a donated output" (and e (eq? 'loop (device-array-error-kind e))
                                                          (substring-index "must be donated" (message-of e)))))
    (let ((e (error-of (lambda () (ssa-function-loop (make-f) `((x . ,x0) (w . ,w0)) steps: 2)))))
      (test-assert "a function without donated outputs cannot loop"
                   (and e (substring-index "needs donated outputs" (message-of e)))))
    (test-assert "a loop needs until: or steps:"
                 (error-of (lambda () (ssa-function-loop step start))))))

;;;; ============================================================
;;;; A backend that keeps values on its device
;;;; ============================================================

;; A stand-in residency backend on the stand-in device.  It runs the replay
;; plan on the host, with the storage of the request's device arrays in
;; place of their constants, and returns kept outputs as device arrays of
;; the stand-in device and fetched ones as futures.  It records the last
;; request.  With decline? true it declines every plan.
(define last-request #f)

;; How the mock backend's next calls fail: #f, runtime (after the call
;; started) or location (before anything is queued).
(define mock-fail #f)

;; With loops? true it runs a loop request to its end on the host replay:
;; it threads each donated output into its argument, stops when the until
;; output is not zero or at the limit, and records the loop in last-loop.
(define last-loop #f)

(define (make-mock-backend #!key (decline? #f) (loops? #f))
  (make-device-backend
   'mock
   (lambda (prog plan pool) (and (not decline?) (list prog plan pool)))
   (lambda (dp constants request)
     (set! last-request request)
     (case mock-fail
       ((runtime) (error 'mock "the device stopped"))
       ((location) (device-array-error 'mock (call-request-function request) 'wrong-device '()
                                       "a check made before anything is queued"))
       (else #f))
     (let ((prog (car dp)) (plan (cadr dp)) (pool (caddr dp)))
       (for-each (lambda (b) (hash-table-set! constants (car b) (device-array-storage (caddr b))))
                 (call-request-bindings request))
       (let* ((specs (ssa-program-output-specs prog))
              (pos (lambda (k) (let ((sp (list-ref specs k))) (if (pair? sp) (car sp) sp))))
              (dl (and loops? (call-request-loop request)))
              (vals
               (if (not dl)
                   (execute-replay-plan plan pool constants)
                   (let loop ((i (+ 1 (device-loop-start dl))))
                     (let* ((vals (execute-replay-plan plan pool constants))
                            (u (device-loop-until dl))
                            (stop? (and u (not (zero? (car (da-list (vector-ref vals (pos u))))))))
                            (limit (device-loop-limit dl)))
                       (if (or stop? (and limit (= i limit)))
                           (begin
                             (set! last-loop dl)
                             (device-loop-form-set! dl 'batched)
                             (device-loop-iterations-set!
                              dl (make-device-array mock-device (make-morphism (s64vector i) '(1) 's64)
                                                    '(1) 's64 '(loop-iterations)))
                             vals)
                           (begin
                             (for-each (lambda (d)
                                         (hash-table-set! constants (cdr d)
                                                          (copy-concrete-array (vector-ref vals (pos (car d))))))
                                       (call-request-donations request))
                             (loop (+ i 1)))))))))
         (for-each (lambda (k)
                     (let ((v (copy-concrete-array (vector-ref vals (pos (car k))))))
                       (vector-set! vals (pos (car k))
                                    (make-device-array mock-device v (vector->list (morph-shape v))
                                                       (morph-dtype v) (cdr k)))))
                   (call-request-keep request))
         (for-each (lambda (k)
                     (let ((v (copy-concrete-array (vector-ref vals (pos k)))))
                       (vector-set! vals (pos k)
                                    (make-array-future mock-device (lambda () #t) (lambda () v) "a fetch"))))
                   (call-request-fetch request))
         vals)))
   device: mock-device residency?: #t))

(test-group "the completion of the call that writes a device array"
  (let* ((done #f)
         (c (make-completion "a call in flight" mock-device (lambda () done)
                             (lambda () (set! done #t) (error 'mock "the call failed"))))
         (y (make-device-array mock-device (copy-concrete-array x0) '(2 3) 'f64 '(output f y 1) c)))
    (test-assert "a device array whose call is in flight is not ready" (not (ready? y)))
    (let ((cp (device-copy y)))
      (test-assert "a copy does not wait for that call" (not done))
      (test-assert "and carries its completion" (eq? c (device-array-completion cp))))
    (let ((fut (device-get-async y)))
      (test-assert "an array future of it does not wait either" (not done))
      (let ((e (error-of (lambda () (future-value fut)))))
        (test-assert "taking its value signals the failure of the call"
                     (and e (substring-index "the call failed" (message-of e))))))))

(test-group "a device array written in place after its call"
  (let* ((done #f)
         (c (make-completion "an update in flight" mock-device (lambda () done) (lambda () (set! done #t))))
         (p (make-device-array mock-device (copy-concrete-array x0) '(2 3) 'f64 '(put "weights"))))
    (test-assert "a put device array is ready" (ready? p))
    (device-array-written-by! p c)
    (test-assert "after written-by! it waits for that work" (not (ready? p)))
    (test-assert "and carries its completion" (eq? c (device-array-completion p)))
    (test "reading it waits for the work" (da-list x0) (begin (device-get p) (if done (da-list x0) '())))
    (device-array-free! p)
    (test "a freed device array cannot be given a writer" 'freed
          (let ((e (error-of (lambda () (device-array-written-by! p c))))) (and e (device-array-error-kind e))))))

(test-group "functions traced on their arguments"
  (let* ((f (make-f wrt: '(w) scalar-output: 'loss trace-with-arguments?: #t))
         (x (device-put x0 mock-device))
         (w (device-put w0 mock-device))
         (e (parameterize ((current-device-backend (make-mock-backend)))
              (error-of (lambda () (ssa-function-call f `((x . ,x) (w . ,w))))))))
    (test "a first call binding device arrays of another device is refused" 'trace-on-device
          (and e (device-array-error? e) (device-array-error-kind e)))
    (test-assert "the message names the function and both arguments, in plain words"
                 (and e (substring-index "f:" (message-of e)) (substring-index "x, w are" (message-of e))
                      (substring-index "Bind the host arrays" (message-of e)) (plain-message? (message-of e))))
    (test "no specialization was made" '() (ssa-function-specializations f))
    (let-values (((o g) (ssa-function-call f `((x . ,x0) (w . ,(device-put w0 (host-device)))) copy?: #t)))
      (test-assert "a first call binding host arrays, or device arrays on the host, is traced"
                   (pair? (ssa-function-specializations f))))))

(test-group "a backend that keeps values on its device"
  (let* ((f (make-f wrt: '(w) scalar-output: 'loss donate: '((z . x))))
         (host (let-values (((o g) (ssa-function-call (make-f wrt: '(w) scalar-output: 'loss) `((x . ,x0) (w . ,w0)) copy?: #t)))
                 (list (da-list (cdr (assq 'y o))) (da-list (cdr (assq 'z o))) (da-list (cdr (assq 'w g))))))
         (backend (make-mock-backend)))
    (parameterize ((current-device-backend backend))
      (let* ((x (device-put x0 mock-device)) (w (device-put w0 mock-device))
             (before mock-downloads))
        (let-values (((o g) (ssa-function-call f `((x . ,x) (w . ,w)) keep: '(y) fetch: '(loss)
                                               keep-gradients: #t)))
          (test "the first call traces on placeholders, without reading the device arrays" before mock-downloads)
          (test-assert "the backend got a call request" (call-request? last-request))
          (test "naming the function and the call" (list 'f (ssa-function-calls f))
                (list (call-request-function last-request) (call-request-call last-request)))
          (test "with each bound device array and its argument" '(w x)
                (sort-names (map cadr (call-request-bindings last-request))))
          (test-assert "the donation" (= 1 (length (call-request-donations last-request))))
          (test-assert "and that the call waits" (call-request-wait? last-request))
          (test-assert "kept outputs are device arrays of the backend's device"
                       (and (eq? mock-device (device-array-device (cdr (assq 'y o))))
                            (eq? mock-device (device-array-device (cdr (assq 'z o))))
                            (eq? mock-device (device-array-device (cdr (assq 'w g))))))
          (test-assert "a fetched output is a future" (array-future? (cdr (assq 'loss o))))
          (test "the values are the host's" host
                (list (value-list (cdr (assq 'y o))) (value-list (cdr (assq 'z o))) (value-list (cdr (assq 'w g)))))
          (test-assert "the donated argument is consumed" (device-array-consumed? x))
          (let-values (((o2 g2) (ssa-function-call f `((x . ,(cdr (assq 'z o))) (w . ,w)))))
            (test "a later call replays on the device, threading the donated output"
                  (map (lambda (v) (+ v 2.0)) (da-list x0)) (value-list (cdr (assq 'z o2))))))))
    ;; y is donated to u, which the function does not read.
    (parameterize ((current-device-backend backend))
      (let* ((g (make-f donate: '((z . x) (y . u))))
             (u (device-put (da-arr (iota 8) '(2 4)) mock-device))
             (u-storage (device-array-storage u))
             (x (device-put x0 mock-device))
             (x-storage (device-array-storage x)))
        (set! mock-released '())
        (let-values (((o gr) (ssa-function-call g `((x . ,x) (w . ,(device-put w0 mock-device)) (u . ,u)))))
          (test "a donated argument the function does not read is not in the request" 1
                (length (call-request-donations last-request)))
          (test-assert "it is consumed" (device-array-consumed? u))
          (test-assert "and its storage released to the device" (memq u-storage mock-released))
          (test-assert "a donated argument the backend did not take is consumed without releasing its storage"
                       (and (device-array-consumed? x) (not (memq x-storage mock-released))))
          (test "the output is the host's" (car host) (value-list (cdr (assq 'y o)))))))
    (parameterize ((current-device-backend backend))
      (let* ((x (device-put x0 mock-device)) (w (device-put w0 mock-device))
             (z (let-values (((o g) (ssa-function-call f `((x . ,x) (w . ,w))))) (cdr (assq 'z o)))))
        (set! mock-fail 'location)
        (error-of (lambda () (ssa-function-call f `((x . ,z) (w . ,w)))))
        (test-assert "a location error leaves a donated argument live" (device-array-live? z))
        (set! mock-fail 'runtime)
        (let ((e (error-of (lambda () (ssa-function-call f `((x . ,z) (w . ,w)))))))
          (set! mock-fail #f)
          (test-assert "a call that fails after it started signals its error" (and e (not (device-array-error? e))))
          (test-assert "and leaves the donated argument failed, not consumed" (device-array-failed? z))
          (test-assert "the other argument stays live" (device-array-live? w))
          (let ((e2 (error-of (lambda () (ssa-function-call f `((x . ,z) (w . ,w)))))))
            (test-assert "using the failed argument again names the failed call and its error"
                         (and e2 (device-array-error? e2)
                              (substring-index "the device stopped" (message-of e2))))))))
    (parameterize ((current-device-backend (make-mock-backend decline?: #t)))
      (let ((e (error-of (lambda ()
                           (ssa-function-call (make-f) `((x . ,(device-put x0 mock-device))
                                                         (w . ,(device-put w0 mock-device))))))))
        (test "a backend that declines the plan is reported" 'no-backend (and e (device-array-error-kind e)))
        (test-assert "with a message that says so" (and e (substring-index "did not take this function's plan" (message-of e))))))
    (parameterize ((current-device-backend
                    (make-device-backend 'plain (lambda (prog plan pool) (list plan pool))
                                         (lambda (dp constants) (execute-replay-plan (car dp) (cadr dp) constants)))))
      (let ((g (make-f)))
        (ssa-function-call g `((x . ,x0) (w . ,w0)))
        (let-values (((o gr) (ssa-function-call g `((x . ,x0) (w . ,w0)) copy?: #t)))
          (test "a backend without residency keeps its two-argument execute" (cadr host)
                (da-list (cdr (assq 'z o)))))))))

(test-group "loops on a backend's device"
  (let* ((one (da-arr '(1) '(1)))
         (make-step
          (lambda ()
            (make-ssa-function
             (lambda (args)
               (let* ((get (lambda (n) (cdr (assq n args))))
                      (t1 (am:var+ (get 't) (am:make-var one #f))))
                 `((x . ,(am:var+ (get 'x) (am:make-var (da-arr '(1 1 1) '(3)) #f)))
                   (t . ,t1)
                   (done . ,(am:make-var (morph>= (am:var-value t1) (am:var-value (get 'stop))) #f))
                   (est . ,(am:var- (get 'stop) t1)))))
             name: 'step donate: '((x . x) (t . t) (done . done)))))
         (start (lambda (dev)
                  (map (lambda (b) (cons (car b) (device-put (cdr b) dev)))
                       `((x . ,(da-arr '(0.5 1.5 2.5) '(3))) (t . ,(da-arr '(0) '(1)))
                         (done . ,(da-arr '(0) '(1))) (stop . ,(da-arr '(5) '(1)))))))
         (count (lambda (o) (inexact->exact (car (value-list (cdr (assq 'loop-iterations o)))))))
         (host (let-values (((o c) (ssa-function-loop (make-step) (start (host-device)) until: 'done max-steps: 100)))
                 (list (count o) (value-list (cdr (assq 'x o))) (value-list (cdr (assq 'est o)))))))
    (parameterize ((current-device-backend (make-mock-backend loops?: #t)))
      (set! last-loop #f)
      (let-values (((o c) (ssa-function-loop (make-step) (start mock-device) until: 'done max-steps: 100
                                             estimate: 'est fetch: '(t))))
        (test-assert "the backend got the loop" last-loop)
        (test "with the limit" 100 (device-loop-limit last-loop))
        (test "after the first iteration, which ran as a call of its own" 1 (device-loop-start last-loop))
        (test-assert "and the until and estimate outputs as output indices"
                     (and (integer? (device-loop-until last-loop))
                          (integer? (device-loop-estimate last-loop))))
        (test "a loop the backend runs gives the host's results" host
              (list (count o) (value-list (cdr (assq 'x o))) (value-list (cdr (assq 'est o)))))
        (test-assert "its donated outputs stay on the device" (device-array? (cdr (assq 'x o))))
        (test-assert "the others come to the host" (not (device-array? (cdr (assq 'est o)))))
        (test-assert "a fetched output is a future" (array-future? (cdr (assq 't o))))
        (test-assert "the history names the loop"
                     (substring-index "output x of a loop of step" (device-array-describe (cdr (assq 'x o)))))))
    (parameterize ((current-device-backend (make-mock-backend)))
      (let-values (((o c) (ssa-function-loop (make-step) (start mock-device) until: 'done max-steps: 100)))
        (test "a backend that ignores the loop runs its first iteration, and the loop goes on one call each" host
              (list (count o) (value-list (cdr (assq 'x o))) (value-list (cdr (assq 'est o))))))
      (let ((e (error-of (lambda () (ssa-function-loop (make-step) (start mock-device) until: 'done max-steps: 2)))))
        (test "max-steps still signals there" 'loop-limit (and e (device-array-error-kind e))))
      (let-values (((o c) (ssa-function-loop (make-step) (start mock-device) steps: 3)))
        (test "as does steps:" '(3 (3.5 4.5 5.5)) (list (count o) (value-list (cdr (assq 'x o)))))))
    (let ((e (error-of (lambda () (ssa-function-loop (make-step) (start (host-device)) until: 'done estimate: "est")))))
      (test-assert "estimate: must name an output" (and e (substring-index "estimate: must name an output" (message-of e)))))))

;;;; ============================================================
;;;; Device memory
;;;; ============================================================

(test-group "device memory"
  (test "the host device keeps no account of its memory" #f (device-memory-info (host-device)))
  (test "byte counts in binary units"
        '("512 bytes" "1.5 KiB" "12.5 MiB" "95.6 GiB")
        (map device-bytes-text (list 512 1536 (* 25 512 1024) 102626885632)))
  (let* ((gib (expt 1024 3))
         (memory `((total . ,(* 96 gib)) (free . ,(* 80 gib)) (free-estimated? . #f) (held . ,(* 6 gib))
                   (held-by . (("the plan 'step'" . ,(* 4 gib)) ("device arrays" . ,(* 2 gib))))
                   (max-allocation . ,(* 96 gib))))
         (dev (object ((device? self) #t) ((device-name self) "Test GPU") ((device-label self) "test (Test GPU)")
                      ((device-memory-info self) memory)))
         (e (error-of (lambda () (device-out-of-memory-error 'alloc dev (* 125 gib) "a buffer for the plan 'step'")))))
    (test-assert "the condition is out of memory" (and e (device-out-of-memory? e)))
    (test-assert "and an exn" (and e ((condition-predicate 'exn) e)))
    (test "its properties"
          (list dev (* 125 gib) "a buffer for the plan 'step'" 'memory (* 96 gib) (* 80 gib) (* 96 gib))
          (list (device-out-of-memory-device e) (device-out-of-memory-requested e) (device-out-of-memory-purpose e)
                (device-out-of-memory-reason e) (device-out-of-memory-total e) (device-out-of-memory-free e)
                (device-out-of-memory-max-allocation e)))
    (test "the owners, largest first" '("the plan 'step'" "device arrays") (map car (device-out-of-memory-held-by e)))
    (test "the message says what needed how much, what the device has, and who holds the rest"
          (string-append "The device test (Test GPU) has too little memory for a buffer for the plan 'step': "
                         "it needs 125.0 GiB; the device has 96.0 GiB in all and 80.0 GiB free. "
                         "This process already holds 6.0 GiB on the device: the plan 'step' 4.0 GiB, device arrays 2.0 GiB. "
                         "The driver and other processes use 10.0 GiB. "
                         "Use smaller arrays or batches, or free the device arrays and functions you no longer need "
                         "(device-array-free!, ssa-function-forget!).")
          (message-of e))
    (let ((e2 (error-of (lambda ()
                          (device-out-of-memory-error 'alloc dev (* 2 gib) "a device array"
                                                      memory: '((total . 1000000000) (free . 900000000)
                                                                (free-estimated? . #t) (held . 0) (held-by)))))))
      (test-assert "an estimated free count says about, and nothing held is said"
                   (and (substring-index "about 858.3 MiB free. This process holds no other memory" (message-of e2))
                        (not (substring-index "driver" (message-of e2))))))
    (let ((e3 (error-of (lambda ()
                          (device-out-of-memory-error 'alloc dev (* 3 gib) "a device array" reason: 'buffer-limit
                                                      memory: `((total . ,(* 4 gib)) (max-allocation . ,gib)))))))
      (test "a request above the largest buffer"
            "The device test (Test GPU) cannot hold a device array in one buffer: it needs 3.0 GiB, and the device allows at most 1.0 GiB per buffer. Use smaller arrays or batches."
            (message-of e3)))
    (let ((e4 (error-of (lambda () (device-out-of-memory-error 'alloc dev 10 "x" memory: #f
                                                               conditions: (list (make-property-condition 'backend 'code 2)))))))
      (test "without an account, the message says only what was needed"
            "The device test (Test GPU) has too little memory for x, which needs 10 bytes. This process holds no other memory on the device. Use smaller arrays or batches, or free the device arrays and functions you no longer need (device-array-free!, ssa-function-forget!)."
            (message-of e4))
      (test "further conditions are composed in" 2 (get-condition-property e4 'backend 'code #f)))))

(test-end "device arrays")
