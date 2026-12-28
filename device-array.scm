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
;;;
;;; Device memory.  A device that keeps an account of its memory answers
;;; device-memory-info.  When a device cannot give the memory something
;;; needs, its backend signals a condition of kinds exn and
;;; device-out-of-memory, whose message says what needed the memory, how
;;; much, what the device has, and what this process already holds on it.

(module array-morphisms-device-array

  (;; devices
   device? device-name device-label host-device host-device?
   device-put device-zeros device-copy

   ;; the operations a device implements
   device-storage-upload device-storage-zeros device-storage-download
   device-storage-download-async device-storage-copy device-storage-release!

   ;; device arrays
   device-array? device-array-shape device-array-dtype device-array-device
   device-array-serial device-array-state device-array-live? device-array-consumed?
   device-array-failed? device-array-completion device-array-origin
   device-array-describe device-array-history-text device-array-origin-text device-array-state-text
   device-array-free!
   device-get device-get-async
   make-device-array device-array-storage device-array-consume! device-array-fail!
   device-array-origin-set! device-array-written-by!
   device-array-check-live

   ;; futures and completions
   array-future? make-array-future future-value
   completion? make-completion completion-description completion-device completed-completion
   ready? block-until-ready!

   ;; location errors
   device-array-error device-array-error? device-array-error-kind
   device-array-error-function device-array-error-problems
   make-problem problem? problem-argument problem-kind problem-expected problem-found problem-history
   problem-text

   ;; device memory
   device-memory-info device-bytes-text
   device-out-of-memory-error device-out-of-memory-message device-out-of-memory?
   device-out-of-memory-device device-out-of-memory-requested device-out-of-memory-purpose
   device-out-of-memory-reason device-out-of-memory-total device-out-of-memory-free
   device-out-of-memory-held-by device-out-of-memory-max-allocation)

  (import scheme
          (chicken base)
          (chicken format)
          (chicken condition)
          (chicken gc)
          (chicken string)
          (only srfi-1 every take drop)
          (only (scheme base) exact-integer?)
          srfi-4
          yasos
          array-morphisms-core
          (only array-morphisms-ssa copy-concrete-array copy-concrete-array-into))

  ;;; ================================================================
  ;;; Devices
  ;;; ================================================================

  ;; The operations of a device.  A device backend's device objects
  ;; implement them.  The storage of a device array is the device's own
  ;; representation of its elements; only the device's operations look
  ;; inside it.
  (define-predicate device?)
  ;; The device's name, such as "host" or "NVIDIA H100".
  (define-operation (device-name dev))
  ;; How messages name the device, such as "host" or "cuda (NVIDIA
  ;; H100)"; the device's name unless the device says otherwise.
  (define-operation (device-label dev) (device-name dev))
  ;; The contents of the host array arr, copied to a new storage.
  (define-operation (device-storage-upload dev arr))
  ;; A new storage of zeros for an array of shape (a list) and dtype.
  (define-operation (device-storage-zeros dev shape dtype))
  ;; A host array holding the contents of storage, of shape and dtype.  With
  ;; into, a typed vector of the dtype with room for the elements, the
  ;; array is over into; otherwise it is over a fresh vector.
  (define-operation (device-storage-download dev storage shape dtype into))
  ;; An array future for the same, started now and not waited for.
  (define-operation (device-storage-download-async dev storage shape dtype))
  ;; A new storage with the same contents as storage.
  (define-operation (device-storage-copy dev storage shape dtype))
  ;; Releases storage; it is not used afterwards.
  (define-operation (device-storage-release! dev storage) (void))
  ;; What the device knows about its memory, as an alist, or #f for a
  ;; device that keeps no account of it (the host).  The entries:
  ;;   total            bytes of memory on the device in all
  ;;   free             bytes free now, or #f when unknown
  ;;   free-estimated?  #t when free is total less what this process holds,
  ;;                    because the device cannot report what is free
  ;;   held             bytes this process holds on the device
  ;;   held-by          (owner . bytes) pairs, largest first; an owner is a
  ;;                    phrase such as "device arrays" or "the plan 'step'"
  ;;   max-allocation   the most bytes one buffer may have
  ;;   idle-release     #t when compiled functions for different shapes
  ;;                    can take turns on the device: while one is idle it
  ;;                    gives its memory up to make room for another, and
  ;;                    takes it back on its next call; #f or absent when
  ;;                    each keeps its memory
  (define-operation (device-memory-info dev) #f)

  (define-predicate host-device?)

  ;; The host device: a device array's storage is a row-major host array
  ;; of its own.
  (define the-host-device
    (object
     ((device? self) #t)
     ((host-device? self) #t)
     ((device-name self) "host")
     ((device-storage-upload self arr) (copy-concrete-array arr))
     ((device-storage-zeros self shape dtype)
      (let* ((n (shape-size (list->vector shape)))
             (v (allocate-typed-vector dtype n))
             (zero (if (memq dtype '(f32 f64)) 0.0 0)))
        (do ((i 0 (+ i 1))) ((= i n)) (typed-vector-set! v dtype i zero))
        (make-morphism v (list->vector shape) dtype)))
     ((device-storage-download self storage shape dtype into)
      (if into (copy-concrete-array-into storage into) (copy-concrete-array storage)))
     ((device-storage-download-async self storage shape dtype)
      (let ((arr (copy-concrete-array storage)))
        (make-array-future self (lambda () #t) (lambda () arr) "a copy from the host device")))
     ((device-storage-copy self storage shape dtype) (copy-concrete-array storage))))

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
  ;; storage     the device's representation of its contents
  ;; shape       a list of extents
  ;; origin      where it came from: (put label), (zeros label),
  ;;             (copy text label), (output function name call),
  ;;             (gradient function argument call) or
  ;;             (loop-output function name iterations), iterations
  ;;             being #f when the loop ran on a device that had not
  ;;             finished it
  ;; state       live, freed, (consumed function call argument) or
  ;;             (failed function call message)
  ;; completion  the completion of the call that writes it, or #f
  (define-record-type device-array
    (%make-device-array serial device storage shape dtype origin state completion)
    device-array?
    (serial device-array-serial)
    (device device-array-device)
    (storage %device-array-storage device-array-storage-set!)
    (shape device-array-shape)
    (dtype device-array-dtype)
    (origin device-array-origin device-array-origin-set!)
    (state device-array-state device-array-state-set!)
    (completion device-array-completion device-array-completion-set!))

  (define serial-counter 0)

  (define (release! da)
    (let ((b (%device-array-storage da)))
      (when b
        (device-array-storage-set! da #f)
        (device-storage-release! (device-array-device da) b))))

  (define (make-device-array device storage shape dtype origin #!optional (completion #f))
    "A device array on device over storage, of shape (a list) and dtype,
     with the history origin (see the record above) and the completion of
     the call that writes it, or #f.  For implementations of devices and
     of calls; programs make device arrays with device-put and its kin.
     The storage is released when the array is freed, consumed or
     collected."
    (set! serial-counter (+ serial-counter 1))
    (let ((da (%make-device-array serial-counter device storage shape dtype origin 'live completion)))
      (set-finalizer! da release!)
      da))

  (define (device-array-live? da) (eq? (device-array-state da) 'live))
  (define (device-array-consumed? da)
    (let ((s (device-array-state da))) (and (pair? s) (eq? (car s) 'consumed))))
  (define (device-array-failed? da)
    (let ((s (device-array-state da))) (and (pair? s) (eq? (car s) 'failed))))

  (define (device-array-consume! da function call argument #!optional (release? #f))
    "Marks da as consumed by call number call of function, which it was
     donated to as argument.  Its storage now belongs to that call, or,
     when release? is true, is released to its device, for a call that
     does not use it."
    (if release? (release! da) (device-array-storage-set! da #f))
    (device-array-state-set! da (list 'consumed function call argument)))

  (define (device-array-written-by! da completion)
    "Records that the work of completion, queued after the call that wrote
     the live device array da, writes da in place: reading da then waits
     for that work.  For implementations of devices that update a device
     array outside a call of a compiled function, as an optimizer does."
    (device-array-check-live 'device-array-written-by! da)
    (device-array-completion-set! da completion))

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
        ((loop-output) (if (cadddr origin)
                           (sprintf "output ~a of a loop of ~a after ~a iterations"
                                    (caddr origin) (cadr origin) (cadddr origin))
                           (sprintf "output ~a of a loop of ~a" (caddr origin) (cadr origin))))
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
             (device-label (device-array-device da)) (device-array-history-text da)))

  (define (device-array-storage da)
    "The storage of the live device array da, for implementations of
     devices and of calls."
    (device-array-check-live 'device-array-storage da)
    (%device-array-storage da))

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
    (make-device-array device (device-storage-upload device arr)
                       (vector->list (morph-shape arr)) (morph-dtype arr) (list 'put label)))

  (define (device-zeros device shape dtype #!key (label #f))
    "A device array of zeros on device, of shape (a list) and dtype."
    (unless (device? device) (error 'device-zeros "not a device" device))
    (unless (and (list? shape) (every (lambda (n) (and (exact-integer? n) (>= n 0))) shape))
      (error 'device-zeros "the shape must be a list of non-negative integers" shape))
    (make-device-array device (device-storage-zeros device shape dtype) shape dtype (list 'zeros label)))

  (define (device-copy da #!key (label #f))
    "A new device array on the device of da with the same contents, which
     does not change when da does.  The copy is made on the device after
     the work queued so far, and does not wait for it: the new array has
     the completion of the call that writes da."
    (device-array-check-live 'device-copy da)
    (let ((dev (device-array-device da)))
      (make-device-array dev (device-storage-copy dev (%device-array-storage da)
                                                  (device-array-shape da) (device-array-dtype da))
                         (device-array-shape da) (device-array-dtype da)
                         (list 'copy (sprintf "an ~a ~a array (~a)" (dtype-text da) (shape-text (device-array-shape da))
                                              (device-array-history-text da))
                               label)
                         (device-array-completion da))))

  (define (device-get da #!key (into #f))
    "Waits for the call that writes the device array da and returns its
     contents as a host array, over a fresh vector or over into, a typed
     vector of da's dtype with room for its elements."
    (device-array-check-live 'device-get da)
    (block-until-ready! da)
    (device-storage-download (device-array-device da) (%device-array-storage da)
                             (device-array-shape da) (device-array-dtype da) into))

  (define (device-get-async da)
    "An array future of the contents of the device array da as they are
     now: a later call that overwrites da does not change it.  Taking its
     value signals the failure of the call that writes da, if it failed."
    (device-array-check-live 'device-get-async da)
    (let ((fut (device-storage-download-async (device-array-device da) (%device-array-storage da)
                                              (device-array-shape da) (device-array-dtype da)))
          (c (device-array-completion da)))
      (if c
          (make-array-future (future-device fut)
                             (lambda () (and (ready? fut) (ready? c)))
                             (lambda () (let ((v (future-value fut))) (block-until-ready! c) v))
                             (future-description fut))
          fut)))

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

;;; ================================================================
  ;;; Device memory
  ;;; ================================================================

  (define (device-bytes-text n)
    "The byte count N as a short phrase in binary units, such as
     \"512 bytes\", \"12.5 MiB\" or \"95.6 GiB\"."
    (define (one-decimal x) (number->string (/ (round (* x 10.0)) 10.0)))
    (cond ((< n 1024) (sprintf "~a bytes" n))
          ((< n (expt 1024 2)) (string-append (one-decimal (/ n 1024.0)) " KiB"))
          ((< n (expt 1024 3)) (string-append (one-decimal (/ n (expt 1024.0 2))) " MiB"))
          (else (string-append (one-decimal (/ n (expt 1024.0 3))) " GiB"))))

  (define (memory-entry memory key)
    (and memory (cond ((assq key memory) => cdr) (else #f))))

  ;; The most owners a message names; the rest are summed.
  (define owners-named 4)

  (define (held-by-text held-by)
    (let* ((named (if (> (length held-by) owners-named) (take held-by owners-named) held-by))
           (rest (drop held-by (length named)))
           (parts (map (lambda (e) (sprintf "~a ~a" (car e) (device-bytes-text (cdr e)))) named)))
      (string-intersperse
       (if (null? rest)
           parts
           (append parts (list (sprintf "~a other owner~a ~a" (length rest) (if (= 1 (length rest)) "" "s")
                                        (device-bytes-text (apply + (map cdr rest)))))))
       ", ")))

  (define (device-out-of-memory-message device requested purpose reason memory #!optional (details #f))
    "The message for a device DEVICE that cannot give REQUESTED bytes for
     PURPOSE, a phrase such as \"a device array of f32 (768 81 512)\".
     REASON is memory (the device has too little memory) or buffer-limit
     (the request is larger than the device allows for one buffer).
     MEMORY is the device's device-memory-info, or #f.  DETAILS, a
     sentence or #f, follows the first sentence: what the memory is for,
     say."
    (let ((label (device-label device))
          (total (memory-entry memory 'total))
          (free (memory-entry memory 'free))
          (estimated? (memory-entry memory 'free-estimated?))
          (held (or (memory-entry memory 'held) 0))
          (held-by (or (memory-entry memory 'held-by) '()))
          (limit (memory-entry memory 'max-allocation)))
      (case reason
        ((buffer-limit)
         (sprintf "The device ~a cannot hold ~a in one buffer: it needs ~a, and the device allows at most ~a per buffer.~a Use smaller arrays or batches."
                  label purpose (device-bytes-text requested) (device-bytes-text (or limit 0))
                  (if details (string-append " " details) "")))
        (else
         (string-append
          (if total
              (sprintf "The device ~a has too little memory for ~a: it needs ~a; the device has ~a in all and ~a~a free."
                       label purpose (device-bytes-text requested) (device-bytes-text total)
                       (if estimated? "about " "") (device-bytes-text (or free 0)))
              (sprintf "The device ~a has too little memory for ~a, which needs ~a." label purpose
                       (device-bytes-text requested)))
          (if details (string-append " " details) "")
          (if (positive? held)
              (sprintf " This process already holds ~a on the device: ~a." (device-bytes-text held)
                       (held-by-text held-by))
              " This process holds no other memory on the device.")
          ;; Memory neither free nor held by this process is used by the
          ;; driver or by other processes; it is named when it is more than
          ;; a twentieth of the device.
          (if (and total free (not estimated?) (> (- total free held) (quotient total 20)))
              (sprintf " The driver and other processes use ~a." (device-bytes-text (- total free held)))
              "")
          " Use smaller arrays or batches, or free the device arrays and functions you no longer need (device-array-free!, ssa-function-forget!).")))))

  (define (device-out-of-memory-error who device requested purpose
                                      #!key (reason 'memory) (memory (device-memory-info device))
                                      (details #f) (conditions '()))
    "Signals that DEVICE cannot give REQUESTED bytes for PURPOSE (see
     device-out-of-memory-message), as a condition of kinds exn and
     device-out-of-memory, composed with CONDITIONS, a list of further
     conditions (a backend's own error, say), and with DETAILS, a sentence
     or #f, after the message's first sentence.  WHO is the procedure that
     signals it.  The properties are device, requested, purpose, reason,
     and from MEMORY (the device's device-memory-info): total, free,
     held-by and max-allocation, each #f when unknown."
    (abort (apply make-composite-condition
                  (make-property-condition
                   'exn 'message (device-out-of-memory-message device requested purpose reason memory details)
                   'location who 'arguments '())
                  (make-property-condition
                   'device-out-of-memory 'device device 'requested requested 'purpose purpose 'reason reason
                   'total (memory-entry memory 'total) 'free (memory-entry memory 'free)
                   'held-by (or (memory-entry memory 'held-by) '())
                   'max-allocation (memory-entry memory 'max-allocation))
                  conditions)))

  (define device-out-of-memory? (condition-predicate 'device-out-of-memory))
  (define device-out-of-memory-device (condition-property-accessor 'device-out-of-memory 'device))
  (define device-out-of-memory-requested (condition-property-accessor 'device-out-of-memory 'requested))
  (define device-out-of-memory-purpose (condition-property-accessor 'device-out-of-memory 'purpose))
  (define device-out-of-memory-reason (condition-property-accessor 'device-out-of-memory 'reason))
  (define device-out-of-memory-total (condition-property-accessor 'device-out-of-memory 'total))
  (define device-out-of-memory-free (condition-property-accessor 'device-out-of-memory 'free))
  (define device-out-of-memory-held-by (condition-property-accessor 'device-out-of-memory 'held-by))
  (define device-out-of-memory-max-allocation
    (condition-property-accessor 'device-out-of-memory 'max-allocation))

  ) ;; end module
