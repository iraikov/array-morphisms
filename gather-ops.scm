;;; gather-ops.scm
;;;
;;; Indexing by data: gathers, which read an array at positions held in
;;; another array, and reductions by index, which combine values into the
;;; positions an index array names.  Included into the
;;; array-morphisms-basic-ops module.
;;;
;;; The operations follow Futhark's indexing inside a map and its
;;; reduce_by_index (generalized histograms), and NumPy's take and
;;; take_along_axis.  A reduction by index is the transpose of the gather
;;; with the same axis: the gradient of a gather is a reduction by index
;;; with +, and the gradient of that reduction with respect to its values
;;; is the gather.
;;;
;;; Indices are arrays of dtype s32, s64, f32 or f64; a float index must
;;; hold an integer.  Negative indices are out of range (there is no
;;; counting from the end).  An index out of range is an error by default;
;;; a gather may instead read a fill value, and a reduction may skip the
;;; value.

(define gather-modes '(error fill))
(define reduce-by-index-modes '(error skip))
(define reduce-by-index-ops '(+ * max min))

(define (check-index-array who idx)
  (unless (array-morphism? idx)
    (error (string-append who ": indices must be an array morphism") idx))
  (unless (index-dtype? (get-morphism-dtype idx))
    (error (string-append who ": indices must have dtype s32, s64, f32 or f64")
           (get-morphism-dtype idx))))

(define (check-gather-axis who axis rank)
  (unless (and (integer? axis) (exact? axis) (< axis rank) (>= axis (- rank)))
    (error (string-append who ": axis out of range") axis rank))
  (normalize-axis axis rank))

;; The fill value converted to dtype: an integer dtype needs an integer.
(define (gather-fill who fill dtype)
  (unless (number? fill) (error (string-append who ": fill must be a number") fill))
  (cond ((dtype-floating? dtype) (exact->inexact fill))
        ((integer? fill) (inexact->exact fill))
        (else (error (string-append who ": the fill of an integer array must be an integer") fill))))

;; The normalized axis and the batch dims of a take-style gather of m by
;; idx, after the checks of shapes and parameters.
(define (check-take who m idx axis batch-dims)
  (let* ((ms (get-morphism-shape m))
         (is (get-morphism-shape idx))
         (rank (vector-length ms))
         (_ (when (= rank 0) (error (string-append who ": the source must have rank 1 or more") ms)))
         (ax (check-gather-axis who axis rank)))
    (unless (and (integer? batch-dims) (exact? batch-dims) (<= 0 batch-dims) (<= batch-dims ax)
                 (<= batch-dims (vector-length is)))
      (error (string-append who ": batch-dims must be between 0 and both the axis and the index rank")
             batch-dims ax (vector-length is)))
    (do ((d 0 (+ d 1))) ((= d batch-dims))
      (unless (= (vector-ref ms d) (vector-ref is d))
        (error (string-append who ": the batch axes of the source and the indices differ") ms is)))
    ax))

;; The normalized axis of a take-along-axis gather of m by idx.
(define (check-along who m idx axis)
  (let* ((ms (get-morphism-shape m))
         (is (get-morphism-shape idx))
         (rank (vector-length ms))
         (_ (when (= rank 0) (error (string-append who ": the source must have rank 1 or more") ms)))
         (ax (check-gather-axis who axis rank)))
    (unless (= (vector-length is) rank)
      (error (string-append who ": the indices must have the rank of the source") is ms))
    (do ((d 0 (+ d 1))) ((= d rank))
      (unless (or (= d ax) (= (vector-ref ms d) (vector-ref is d)))
        (error (string-append who ": the indices and the source differ in an axis other than axis")
               is ms)))
    ax))

(define (make-gather who m idx ax batch-dims mode fill along?)
  (unless (memq mode gather-modes)
    (error (string-append who ": mode must be error or fill") mode))
  (let* ((dtype (get-morphism-dtype m))
         (fill  (gather-fill who fill dtype))
         (shape (gather-shape (get-morphism-shape m) (get-morphism-shape idx) ax batch-dims along?)))
    (morphism-expr (gensym 'morph-)
                   (if along? 'gather-along 'gather)
                   (list m idx)
                   (make-gather-index-fn ax batch-dims mode fill along?)
                   shape
                   dtype
                   `((axis . ,ax) (batch-dims . ,batch-dims) (mode . ,mode) (fill . ,fill))
                   (if along? (get-morphism-batch-axis idx) -1))))

(define (morph-gather m indices #!key (axis 0) (batch-dims 0) (mode 'error) (fill 0))
  "Read m at the positions held in indices along axis (NumPy take, with
   TensorFlow's batch_dims).

   Args:
     m: the source array, of rank 1 or more
     indices: an array of dtype s32, s64, f32 or f64 holding positions
           along axis of m
     axis: the axis of m that indices select along; negative values count
           from the end
     batch-dims: the number of leading axes m and indices share (at most
           axis); a position of these axes indexes both arrays
     mode: error to signal an error for an index out of range, fill to
           read fill there
     fill: the value read for an index out of range in mode fill

   The output has the axes of m before axis, then the axes of indices
   after the batch axes, then the axes of m after axis:
     out[b, p, j, q] = m[b, p, indices[b, j], q]
   for batch positions b, positions p and q of the other axes of m, and j
   of the index axes.  An embedding lookup is (morph-gather table ids).

   Returns:
     A morphism of m's dtype (op gather)."
  (check-index-array "morph-gather" indices)
  (unless (array-morphism? m) (error "morph-gather: the source must be an array morphism" m))
  (let ((ax (check-take "morph-gather" m indices axis batch-dims)))
    (make-gather "morph-gather" m indices ax batch-dims mode fill #f)))

(define (morph-gather-along m indices axis #!key (mode 'error) (fill 0))
  "Read m along axis at the positions held in indices, which has the rank
   of m (NumPy take_along_axis): out[p, i, q] = m[p, indices[p, i, q], q].

   Args:
     m: the source array, of rank 1 or more
     indices: an array of dtype s32, s64, f32 or f64 of m's rank, with the
           extents of m in every axis but axis
     axis: the axis along which indices select; negative values count
           from the end
     mode, fill: as for morph-gather

   Picking the logit of each row's target class is
   (morph-gather-along logits targets -1), targets of shape [N 1].

   Returns:
     A morphism of the shape of indices and the dtype of m (op
     gather-along)."
  (check-index-array "morph-gather-along" indices)
  (unless (array-morphism? m) (error "morph-gather-along: the source must be an array morphism" m))
  (let ((ax (check-along "morph-gather-along" m indices axis)))
    (make-gather "morph-gather-along" m indices ax 0 mode fill #t)))

(define (make-reduce-by-index who op dest idx values ax batch-dims mode order along?)
  (unless (memq op reduce-by-index-ops)
    (error (string-append who ": op must be +, *, max or min") op))
  (unless (memq mode reduce-by-index-modes)
    (error (string-append who ": mode must be error or skip") mode))
  (unless (memq order '(sequential unspecified))
    (error (string-append who ": order must be sequential or unspecified") order))
  (unless (array-morphism? values)
    (error (string-append who ": values must be an array morphism") values))
  (let ((expected (gather-shape (get-morphism-shape dest) (get-morphism-shape idx) ax batch-dims along?)))
    (unless (equal? (get-morphism-shape values) expected)
      (error (string-append who ": values must have the shape of the gather of dest by indices")
             (get-morphism-shape values) expected)))
  (morphism-expr (gensym 'morph-)
                 (if along? 'reduce-by-index-along 'reduce-by-index)
                 (list dest idx values)
                 (make-reduce-by-index-fn op ax batch-dims mode order along?)
                 (get-morphism-shape dest)
                 (get-morphism-dtype dest)
                 `((op . ,op) (axis . ,ax) (batch-dims . ,batch-dims) (mode . ,mode) (order . ,order))
                 (get-morphism-batch-axis dest)))

(define (morph-reduce-by-index op dest indices values #!key (axis 0) (batch-dims 0) (mode 'error)
                               (order 'sequential))
  "Combine the elements of values into dest at the positions held in
   indices: the transpose of (morph-gather dest indices ...).  With op +
   this is a scatter-add.

   Args:
     op: +, *, max or min
     dest: the starting values; the result has its shape and dtype
     indices: an array of dtype s32, s64, f32 or f64 of positions along
           axis of dest
     values: an array of the shape (morph-gather dest indices ...) has
     axis, batch-dims: as for morph-gather
     mode: error to signal an error for an index out of range, skip to
           drop the values whose index is out of range
     order: sequential to combine the values that meet at one element in
           the row-major order of their positions, which makes the result
           the same on every run; unspecified to let a backend choose

   Each element of the result is its element of dest combined, in turn,
   with every value whose position the gather would read from it:
     out[b, p, indices[b, j], q] = out[...] op values[b, p, j, q].
   Values are combined in the accumulator precision of dest's dtype and
   rounded after every step.

   Returns:
     A morphism of dest's shape and dtype (op reduce-by-index)."
  (unless (array-morphism? dest)
    (error "morph-reduce-by-index: dest must be an array morphism" dest))
  (check-index-array "morph-reduce-by-index" indices)
  (let ((ax (check-take "morph-reduce-by-index" dest indices axis batch-dims)))
    (make-reduce-by-index "morph-reduce-by-index" op dest indices values ax batch-dims mode order #f)))

(define (morph-reduce-by-index-along op dest indices values axis #!key (mode 'error)
                                     (order 'sequential))
  "Combine the elements of values into dest along axis at the positions
   held in indices, which has the rank of dest: the transpose of
   (morph-gather-along dest indices axis).

   Args:
     op, dest, mode, order: as for morph-reduce-by-index
     indices: an array of dtype s32, s64, f32 or f64 of dest's rank, with
           the extents of dest in every axis but axis
     values: an array of the shape of indices
     axis: the axis along which indices select

   out[p, indices[p, i, q], q] = out[...] op values[p, i, q].

   Returns:
     A morphism of dest's shape and dtype (op reduce-by-index-along)."
  (unless (array-morphism? dest)
    (error "morph-reduce-by-index-along: dest must be an array morphism" dest))
  (check-index-array "morph-reduce-by-index-along" indices)
  (let ((ax (check-along "morph-reduce-by-index-along" dest indices axis)))
    (make-reduce-by-index "morph-reduce-by-index-along" op dest indices values ax 0 mode order #t)))
