;;;; device-array.scm - arrays that live on a device
;;;
;;; A device is where a computation runs and keeps its arrays: the host,
;;; or a GPU through a device backend.  A device array is an opaque value
;;; for one array on one device.  It knows its shape, its dtype and its
;;; history (where it came from, and whether it was consumed or belongs to
;;; a call that failed), and its contents are read only through device-get
;;; or device-get-async.
;;;
;;;   (define x (device-put arr (host-device) label: "batch"))
;;;   (device-array-shape x)            ; => (32 64)
;;;   (device-get x)                    ; => a fresh host array
;;;   (device-array-describe x)
;;;     ; => "f64 (32 64) on host, put on the device with label \"batch\"."
;;;
;;; The host is a device too: its device arrays hold a private copy of an
;;; array and are always ready, so code written against device arrays runs
;;; and is tested without a GPU.  A device backend provides other devices
;;; by implementing the device operations below on its own device objects.
;;;
;;; Readiness.  A device array written by a call that has not finished, an
;;; array future (a host copy still on its way) and a completion (one call
;;; that was not waited for) answer ready? without waiting, and
;;; block-until-ready! waits.  Waiting signals any error the call found.
;;;
;;; Location errors.  A problem with where a value is, such as an argument
;;; on the wrong device or a device array that was consumed, is signalled
;;; as a condition of kinds exn and device-array, whose properties say
;;; which function, which arguments and what each argument's history is.

(module array-morphisms-device-array

  (;; devices
   device? device-name host-device host-device?
   device-put device-zeros device-copy

   ;; the operations a device implements
   device-backing-upload device-backing-zeros device-backing-download
   device-backing-download-async device-backing-copy device-backing-release!

   ;; device arrays
   device-array? device-array-shape device-array-dtype device-array-device
   device-array-serial device-array-state device-array-live? device-array-consumed?
   device-array-failed? device-array-completion device-array-origin
   device-array-describe device-array-history-text device-array-origin-text device-array-state-text
   device-array-free!
   device-get device-get-async
   make-device-array device-array-backing device-array-consume! device-array-fail!
   device-array-origin-set!
   device-array-check-live

   ;; futures and completions
   array-future? make-array-future future-value
   completion? make-completion completion-description completion-device completed-completion
   ready? block-until-ready!

   ;; location errors
   device-array-error device-array-error? device-array-error-kind
   device-array-error-function device-array-error-problems
   make-problem problem? problem-argument problem-kind problem-expected problem-found problem-history
   problem-text)

  (import scheme
          (chicken base)
          (chicken format)
          (chicken condition)
          (chicken gc)
          (chicken string)
          (only srfi-1 every)
          (only (scheme base) exact-integer?)
          srfi-4
          yasos
          array-morphisms-core
          (only array-morphisms-ssa copy-concrete-array copy-concrete-array-into))

  ;;; ================================================================
  ;;; Devices
  ;;; ================================================================

  ;; The operations of a device.  A device backend's device objects
  ;; implement them.  A backing is the device's own representation of the
  ;; contents of one array; only the device's operations look inside it.
  (define-predicate device?)
  ;; A short name, such as "host" or "cuda:0 (NVIDIA H100)", for messages.
  (define-operation (device-name dev))
  ;; The contents of the host array arr, copied to a new backing.
  (define-operation (device-backing-upload dev arr))
  ;; A new backing of zeros for an array of shape (a list) and dtype.
  (define-operation (device-backing-zeros dev shape dtype))
  ;; A host array holding the contents of backing, of shape and dtype.  With
  ;; into, a typed vector of the dtype with room for the elements, the
  ;; array is over into; otherwise it is over a fresh vector.
  (define-operation (device-backing-download dev backing shape dtype into))
  ;; An array future for the same, started now and not waited for.
  (define-operation (device-backing-download-async dev backing shape dtype))
  ;; A new backing with the same contents as backing.
  (define-operation (device-backing-copy dev backing shape dtype))
  ;; Releases backing; it is not used afterwards.
  (define-operation (device-backing-release! dev backing) (void))

  (define-predicate host-device?)

  ;; The host device: a backing is a row-major host array of its own.
  (define the-host-device
    (object
     ((device? self) #t)
     ((host-device? self) #t)
     ((device-name self) "host")
     ((device-backing-upload self arr) (copy-concrete-array arr))
     ((device-backing-zeros self shape dtype)
      (let* ((n (shape-size (list->vector shape)))
             (v (allocate-typed-vector dtype n))
             (zero (if (memq dtype '(f32 f64)) 0.0 0)))
        (do ((i 0 (+ i 1))) ((= i n)) (typed-vector-set! v dtype i zero))
        (make-morphism v (list->vector shape) dtype)))
     ((device-backing-download self backing shape dtype into)
      (if into (copy-concrete-array-into backing into) (copy-concrete-array backing)))
     ((device-backing-download-async self backing shape dtype)
      (let ((arr (copy-concrete-array backing)))
        (make-array-future self (lambda () #t) (lambda () arr) "a copy from the host device")))
     ((device-backing-copy self backing shape dtype) (copy-concrete-array backing))))

  (define (host-device)
    "The host device."
    the-host-device)

  ;;; ================================================================
  ;;; Futures and completions
  ;;; ================================================================

  ;; A host copy of an array still on its way.  ready-proc tells, without
  ;; waiting, whether it has arrived; value-proc waits for it and returns
  ;; the host array.
  (define-record-type array-future
    (%make-array-future device ready-proc value-proc description value)
    array-future?
    (device future-device)
    (ready-proc future-ready-proc)
    (value-proc future-value-proc)
    (description future-description)
    (value future-cached-value future-cached-value-set!))

  (define (make-array-future device ready-proc value-proc description)
    "An array future of device, for implementations of devices: ready-proc,
     a procedure of no arguments, says without waiting whether the copy
     has arrived; value-proc waits for it and returns the host array.
     description says what is being copied, for messages."
    (%make-array-future device ready-proc value-proc description #f))

  (define (future-value fut)
    "The host array of the array future fut, waiting for it if it has not
     arrived.  Later calls return the same array."
    (unless (array-future? fut) (error 'future-value "not an array future" fut))
    (or (future-cached-value fut)
        (let ((v ((future-value-proc fut))))
          (future-cached-value-set! fut v)
          v)))

  ;; One call (or one loop) that was not waited for.  ready-proc tells,
  ;; without waiting, whether it has finished; wait-proc waits for it and
  ;; signals any error it found.
  (define-record-type completion
    (make-completion description device ready-proc wait-proc)
    completion?
    (description completion-description)
    (device completion-device)
    (ready-proc completion-ready-proc)
    (wait-proc completion-wait-proc))

  (define (completed-completion description device)
    "A completion of a call on device that has already finished, as every
     call on the host device has."
    (make-completion description device (lambda () #t) void))

  (define (ready? x)
    "True when x, a device array, an array future or a completion, no
     longer waits for any work; never waits itself."
    (cond ((device-array? x) (let ((c (device-array-completion x))) (or (not c) (ready? c))))
          ((array-future? x) (or (and (future-cached-value x) #t) ((future-ready-proc x))))
          ((completion? x) ((completion-ready-proc x)))
          (else (error 'ready? "not a device array, an array future or a completion" x))))

  (define (block-until-ready! x)
    "Waits until x, a device array, an array future or a completion, no
     longer waits for any work, signalling any error the work found, and
     returns x."
    (cond ((device-array? x) (let ((c (device-array-completion x))) (when c (block-until-ready! c))))
          ((array-future? x) (future-value x))
          ((completion? x) ((completion-wait-proc x)))
          (else (error 'block-until-ready! "not a device array, an array future or a completion" x)))
    x)

  ;;; ================================================================
  ;;; Device arrays
  ;;; ================================================================

  ;; serial      a number of its own, for messages and keys
  ;; backing     the device's representation of its contents
  ;; shape       a list of extents
  ;; origin      where it came from: (put label), (zeros label),
  ;;             (copy text label), (output function name call),
  ;;             (gradient function argument call) or
  ;;             (loop-output function name iterations)
  ;; state       live, freed, (consumed function call argument) or
  ;;             (failed function call message)
  ;; completion  the completion of the call that writes it, or #f
  (define-record-type device-array
    (%make-device-array serial device backing shape dtype origin state completion)
    device-array?
    (serial device-array-serial)
    (device device-array-device)
    (backing %device-array-backing device-array-backing-set!)
    (shape device-array-shape)
    (dtype device-array-dtype)
    (origin device-array-origin device-array-origin-set!)
    (state device-array-state device-array-state-set!)
    (completion device-array-completion device-array-completion-set!))

  (define serial-counter 0)

  (define (release! da)
    (let ((b (%device-array-backing da)))
      (when b
        (device-array-backing-set! da #f)
        (device-backing-release! (device-array-device da) b))))

  (define (make-device-array device backing shape dtype origin #!optional (completion #f))
    "A device array on device over backing, of shape (a list) and dtype,
     with the history origin (see the record above) and the completion of
     the call that writes it, or #f.  For implementations of devices and
     of calls; programs make device arrays with device-put and its kin.
     The backing is released when the array is freed, consumed or
     collected."
    (set! serial-counter (+ serial-counter 1))
    (let ((da (%make-device-array serial-counter device backing shape dtype origin 'live completion)))
      (set-finalizer! da release!)
      da))

  (define (device-array-live? da) (eq? (device-array-state da) 'live))
  (define (device-array-consumed? da)
    (let ((s (device-array-state da))) (and (pair? s) (eq? (car s) 'consumed))))
  (define (device-array-failed? da)
    (let ((s (device-array-state da))) (and (pair? s) (eq? (car s) 'failed))))

  (define (device-array-consume! da function call argument)
    "Marks da as consumed by call number call of function, which it was
     donated to as argument; its backing now belongs to that call."
    (device-array-state-set! da (list 'consumed function call argument))
    (device-array-backing-set! da #f))

  (define (device-array-fail! da function call message)
    "Marks da as belonging to call number call of function, which failed
     with message."
    (device-array-state-set! da (list 'failed function call message)))

  (define (dtype-text da) (symbol->string (device-array-dtype da)))

  (define (shape-text shape)
    (string-append "(" (string-intersperse (map number->string shape) " ") ")"))

  (define (origin-text origin)
    (let ((label (lambda (l) (if l (sprintf " with label ~s" l) ""))))
      (case (car origin)
        ((put) (string-append "put on the device" (label (cadr origin))))
        ((zeros) (string-append "made as zeros" (label (cadr origin))))
        ((copy) (string-append "copied" (label (caddr origin)) " from " (cadr origin)))
        ((output) (sprintf "output ~a of ~a call ~a" (caddr origin) (cadr origin) (cadddr origin)))
        ((gradient) (sprintf "the gradient for argument ~a of ~a call ~a"
                             (caddr origin) (cadr origin) (cadddr origin)))
        ((loop-output) (sprintf "output ~a of a loop of ~a after ~a iterations"
                                (caddr origin) (cadr origin) (cadddr origin)))
        (else (sprintf "~a" origin)))))

  (define (state-text state)
    (cond ((eq? state 'live) #f)
          ((eq? state 'freed) "freed")
          ((eq? (car state) 'consumed)
           (sprintf "consumed by ~a call ~a (donated to argument ~a)" (cadr state) (caddr state) (cadddr state)))
          ((eq? (car state) 'failed)
           (sprintf "written by ~a call ~a, which failed: ~a" (cadr state) (caddr state) (cadddr state)))
          (else (sprintf "~a" state))))

  (define (device-array-origin-text da)
    "Where da came from, in a few words."
    (origin-text (device-array-origin da)))

  (define (device-array-state-text da)
    "What became of da, in a few words, or #f when it is live."
    (state-text (device-array-state da)))

  (define (device-array-history-text da)
    "Where da came from and what became of it, in a few words: its origin
     and, unless it is live, its state."
    (let ((s (state-text (device-array-state da))))
      (string-append (origin-text (device-array-origin da)) (if s (string-append ", " s) ""))))

  (define (device-array-describe da)
    "A one-sentence account of the device array da: its dtype, shape and
     device, where it came from, and whether it was consumed, freed or
     written by a call that failed."
    (sprintf "~a ~a on ~a, ~a." (dtype-text da) (shape-text (device-array-shape da))
             (device-name (device-array-device da)) (device-array-history-text da)))

  (define (device-array-backing da)
    "The backing of the live device array da, for implementations of
     devices and of calls."
    (device-array-check-live 'device-array-backing da)
    (%device-array-backing da))

  (define (device-array-check-live who da)
    "Signals a device-array error unless da is live: it names what became
     of da, and for a consumed array says how to keep its value."
    (unless (device-array? da) (error who "not a device array" da))
    (let ((s (device-array-state da)))
      (unless (eq? s 'live)
        (let ((kind (cond ((eq? s 'freed) 'freed) ((eq? (car s) 'consumed) 'consumed) (else 'failed-input))))
          (device-array-error
           who #f kind
           (list (make-problem #f kind "a live device array" (state-text s) (device-array-history-text da)))
           (string-append
            (sprintf "~a: the device array ~a" who (device-array-describe da))
            (case kind
              ((consumed) " Its value can be kept by asking for it with fetch: in the call that donates it, or with device-get-async before that call.")
              (else ""))))))))

  (define (device-put arr device #!key (label #f))
    "A device array on device holding a copy of the host array arr.  label,
     a string or #f, names it in its history."
    (unless (concrete-array? arr) (error 'device-put "not a host array" arr))
    (unless (device? device) (error 'device-put "not a device" device))
    (make-device-array device (device-backing-upload device arr)
                       (vector->list (morph-shape arr)) (morph-dtype arr) (list 'put label)))

  (define (device-zeros device shape dtype #!key (label #f))
    "A device array of zeros on device, of shape (a list) and dtype."
    (unless (device? device) (error 'device-zeros "not a device" device))
    (unless (and (list? shape) (every (lambda (n) (and (exact-integer? n) (>= n 0))) shape))
      (error 'device-zeros "the shape must be a list of non-negative integers" shape))
    (make-device-array device (device-backing-zeros device shape dtype) shape dtype (list 'zeros label)))

  (define (device-copy da #!key (label #f))
    "A new device array on the device of da with the same contents, which
     does not change when da does."
    (device-array-check-live 'device-copy da)
    (block-until-ready! da)
    (let ((dev (device-array-device da)))
      (make-device-array dev (device-backing-copy dev (%device-array-backing da)
                                                  (device-array-shape da) (device-array-dtype da))
                         (device-array-shape da) (device-array-dtype da)
                         (list 'copy (sprintf "an ~a ~a array (~a)" (dtype-text da) (shape-text (device-array-shape da))
                                              (device-array-history-text da))
                               label))))

  (define (device-get da #!key (into #f))
    "Waits for the call that writes the device array da and returns its
     contents as a host array, over a fresh vector or over into, a typed
     vector of da's dtype with room for its elements."
    (device-array-check-live 'device-get da)
    (block-until-ready! da)
    (device-backing-download (device-array-device da) (%device-array-backing da)
                             (device-array-shape da) (device-array-dtype da) into))

  (define (device-get-async da)
    "An array future of the contents of the device array da as they are
     now: a later call that overwrites da does not change it."
    (device-array-check-live 'device-get-async da)
    (device-backing-download-async (device-array-device da) (%device-array-backing da)
                                   (device-array-shape da) (device-array-dtype da)))

  (define (device-array-free! da)
    "Releases the memory of the device array da now; da cannot be used
     afterwards.  Does nothing when da is not live."
    (when (device-array-live? da)
      (release! da)
      (device-array-state-set! da 'freed)))

  ;;; ================================================================
  ;;; Location errors
  ;;; ================================================================

  ;; One problem with one argument of a call: the argument's name (#f when
  ;; the problem is with a value, not an argument), the kind of problem,
  ;; what was expected and found, and the history of the value.
  (define-record-type problem
    (make-problem argument kind expected found history)
    problem?
    (argument problem-argument)
    (kind problem-kind)
    (expected problem-expected)
    (found problem-found)
    (history problem-history))

  (define (problem-text p)
    "The problem p as a phrase for a message."
    (let ((arg (problem-argument p)))
      (case (problem-kind p)
        ((wrong-device)
         (sprintf "~a is on ~a (~a), but ~a" arg (problem-found p) (problem-history p) (problem-expected p)))
        ((no-backend)
         (sprintf "~a is on ~a (~a), but ~a" arg (problem-found p) (problem-history p) (problem-expected p)))
        ((consumed)
         (sprintf "~a was ~a" (or arg "the value") (problem-found p)))
        ((failed-input)
         (sprintf "~a was ~a" (or arg "the value") (problem-found p)))
        ((freed)
         (sprintf "~a was freed (~a)" (or arg "the value") (problem-history p)))
        ((dtype shape)
         (sprintf "~a has ~a ~a, but the call needs ~a" arg (problem-kind p) (problem-found p) (problem-expected p)))
        (else
         (sprintf "~a: ~a~a" (or arg "the value") (problem-found p)
                  (if (problem-expected p) (sprintf " (expected ~a)" (problem-expected p)) ""))))))

  (define (device-array-error who function kind problems message)
    "Signals a condition of kinds exn and device-array with the message
     message and the properties kind (a symbol), function (the name of the
     function called, or #f) and problems (a list of problems; see
     make-problem)."
    (abort (make-composite-condition
            (make-property-condition 'exn 'message message 'location who 'arguments '())
            (make-property-condition 'device-array 'kind kind 'function function 'problems problems))))

  (define device-array-error? (condition-predicate 'device-array))
  (define device-array-error-kind (condition-property-accessor 'device-array 'kind))
  (define device-array-error-function (condition-property-accessor 'device-array 'function))
  (define device-array-error-problems (condition-property-accessor 'device-array 'problems))

  ) ;; end module
