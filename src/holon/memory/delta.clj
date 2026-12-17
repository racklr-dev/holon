(ns holon.memory.delta
  "Gated delta-rule associative memory: the compressed-memory expert.

  A fixed-size state matrix S (value-dim x key-dim) is read by a query key and
  written by a local delta rule (DeltaNet / test-time memory idea):

      pred = S k
      err  = v - pred
      S   <- gamma * S + beta * err k^T / ||k||^2

  With decay gamma = 1 it is the plain delta rule: a key written once is
  recalled exactly when keys are orthogonal, and repeated writes solve least
  squares over the stored pairs. The state has constant size regardless of
  stream length, and the update is local (no backpropagation through time).
  Keys and values are double arrays; keys should be approximately unit norm
  (the division by ||k||^2 makes it safe for any non-zero key)."
  (:refer-clojure :exclude [read reset!]))

(set! *unchecked-math* true)

(defn make-delta-memory
  "A memory mapping key-dim vectors to value-dim vectors. State starts at zero."
  [^long key-dim ^long value-dim]
  {:key-dim key-dim
   :value-dim value-dim
   :state (double-array (* value-dim key-dim))
   :writes (long-array [0])})

(defn writes ^long [mem] (let [^longs w (:writes mem)] (aget w 0)))

(defn reset!
  "Zero the state in place."
  [mem]
  (let [^doubles s (:state mem)]
    (java.util.Arrays/fill s 0.0))
  (aset ^longs (:writes mem) 0 0)
  mem)

(defn decay!
  "Multiply the whole state by gamma (forgetting factor)."
  [mem ^double gamma]
  (let [^doubles s (:state mem)
        n (alength s)]
    (dotimes [i n] (aset s i (* gamma (aget s i)))))
  mem)

(defn- one-hot-index
  "Index of the single 1.0 entry when key is a one-hot vector, else -1.
  Scans O(key-dim) and rejects vectors with any other nonzero value."
  ^long [^doubles key]
  (let [n (alength key)]
    (loop [i 0 found -1]
      (if (< i n)
        (let [x (aget key i)]
          (if (== x 0.0)
            (recur (inc i) found)
            (if (and (== x 1.0) (neg? found))
              (recur (inc i) i)
              (recur (inc i) -2))))
        (if (and (>= found 0) (not= found -2)) found -1)))))

(defn- read-general ^doubles [^long key-dim ^long value-dim ^doubles state ^doubles key]
  (let [y (double-array value-dim)]
    (dotimes [i value-dim]
      (let [off (* (long i) key-dim)]
        (loop [j 0 acc 0.0]
          (if (< (long j) key-dim)
            (recur (inc j) (+ acc (* (aget state (+ off j)) (aget key j))))
            (aset y i acc)))))
    y))

(defn read
  "Recall y = S k for query key k (double-array). Returns a fresh double-array.
  A one-hot key takes an O(value-dim) column-copy fast path. The fast path is
  equivalent to the dense multiply for finite state entries; non-finite state
  entries are not scanned and may differ from the dense 0*NaN/Inf propagation."
  ^doubles [{:keys [^long key-dim ^long value-dim ^doubles state]} ^doubles key]
  (let [c (one-hot-index key)]
    (if (neg? c)
      (read-general key-dim value-dim state key)
      (let [y (double-array value-dim)]
        (dotimes [i value-dim]
          (aset y i (aget state (+ (* (long i) key-dim) c))))
        y))))

(defn observe!
  "One gated delta-rule write of key -> value:
  S <- gamma*S + beta * (v - (gamma*S) k) k^T / ||k||^2.
  Mutates the state arrays in place and returns the memory. A one-hot key
  with gamma = 1 and finite beta takes an O(value-dim) column-update fast
  path, equivalent to the dense update for finite state entries; non-finite
  state entries still take the fast path and are not scanned."
  ([mem key value] (observe! mem key value 1.0 1.0))
  ([{:keys [^long key-dim ^long value-dim ^doubles state] :as mem}
    ^doubles key ^doubles value ^double beta ^double gamma]
   (let [one-hot-c (if (and (== gamma 1.0)
                            (pos? beta)
                            (< beta Double/POSITIVE_INFINITY))
                     (one-hot-index key)
                     -1)]
     (if (>= one-hot-c 0)
       ;; O(value-dim) update of one state column, exact twin of the dense path
       (let [c (long one-hot-c)]
         (dotimes [i value-dim]
           (let [idx (+ (* (long i) key-dim) c)
                 e (- (aget value i) (aget state idx))]
             (when (not= e 0.0)
               (aset state idx (+ (aget state idx) (* beta e))))))
         (let [^longs wr (:writes mem)]
           (aset wr 0 (inc (aget wr 0)))))
       (let [knorm (loop [j 0 acc 0.0]
                     (if (< (long j) key-dim)
                       (let [x (aget key j)] (recur (inc j) (+ acc (* x x))))
                       acc))]
         ;; decay
         (when (not= gamma 1.0)
           (dotimes [i (alength state)] (aset state i (* gamma (aget state i)))))
         (when (and (pos? beta) (> knorm 1e-12))
           (let [coef (/ beta knorm)
                 err (double-array value-dim)]
             ;; err = value - S k
             (dotimes [i value-dim]
               (let [off (* (long i) key-dim)
                     pred (loop [j 0 acc 0.0]
                            (if (< (long j) key-dim)
                              (recur (inc j) (+ acc (* (aget state (+ off j)) (aget key j))))
                              acc))]
                 (aset err i (- (aget value i) pred))))
             ;; rank-one update
             (dotimes [i value-dim]
               (let [off (* (long i) key-dim)
                     e (aget err i)]
                 (when (not= e 0.0)
                   (let [scale (* coef e)]
                     (dotimes [j key-dim]
                       (aset state (+ off j) (+ (aget state (+ off j)) (* scale (aget key j))))))))))
           (let [^longs wr (:writes mem)]
             (aset wr 0 (inc (aget wr 0)))))))
     mem)))

(defn squared-error
  "Mean squared error between two equal-length double arrays."
  ^double [^doubles a ^doubles b]
  (let [n (alength a)]
    (if (zero? n) 0.0
        (/ (loop [i 0 s 0.0]
             (if (< i n)
               (let [d (- (aget a i) (aget b i))]
                 (recur (inc i) (+ s (* d d))))
               s))
           (double n)))))
