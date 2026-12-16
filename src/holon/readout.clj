(ns holon.readout
  "Online softmax readout over sparse binary inputs, the classifier in Cui,
  Ahmad & Hawkins (2016) section 3.4:

      a_j = sum_i w_ij x_i
      y_j = exp(a_j) / sum_k exp(a_k)
      delta w_ij = lambda * (z_j - y_j) * x_i

  Only active input bits contribute, so the update is local and sparse. The
  readout maps predicted/active cells or any SDR bits to a class distribution;
  it is trained one example at a time, online."
  (:refer-clojure :exclude [update]))

(set! *unchecked-math* true)

(defn make-readout
  "A readout with `n-classes` outputs over `n-inputs` sparse input bits.
  Weights live in a flat double-array (class-major) and are updated in
  place by `observe!`."
  [^long n-classes ^long n-inputs]
  {:n-classes n-classes
   :n-inputs n-inputs
   :weights (double-array (* n-classes n-inputs))})

(defn logits
  "Raw class scores for sparse active input bits `x` (sorted long-array or seq)."
  ^doubles [{:keys [^long n-classes ^long n-inputs ^doubles weights]} x]
  (let [^longs x (if (instance? (Class/forName "[J") x) x (long-array (map long x)))
        out (double-array n-classes)]
    (dotimes [j n-classes]
      (let [off (* (long j) n-inputs)]
        (loop [i 0 acc 0.0]
          (if (< i (alength x))
            (let [bit (aget x i)]
              (recur (inc i) (+ acc (aget weights (+ off bit)))))
            (aset out j acc)))))
    out))

(defn softmax ^doubles [^doubles z]
  (let [n (alength z)
        mx (loop [i 0 m (- (Double/MAX_VALUE))]
             (if (< i n) (recur (inc i) (Math/max (double m) (aget z i))) m))
        ex (double-array n)
        total (loop [i 0 s 0.0]
                (if (< i n)
                  (let [e (Math/exp (- (aget z i) mx))]
                    (aset ex i e)
                    (recur (inc i) (+ s e)))
                  s))]
    (dotimes [i n] (aset ex i (/ (aget ex i) total)))
    ex))

(defn predict
  "Class probabilities for sparse input `x`."
  ^doubles [readout x]
  (softmax (logits readout x)))

(defn observe!
  "One online update towards `target` class with learning rate `lambda`
  (paper eq. 3.8). Returns the probabilities predicted before the update."
  [readout x ^long target ^double lambda]
  (let [{:keys [^long n-classes ^long n-inputs ^doubles weights]} readout
        ^longs x (if (instance? (Class/forName "[J") x) x (long-array (map long x)))
        p (predict readout x)]
    (dotimes [j n-classes]
      (let [delta (* lambda (- (if (= j target) 1.0 0.0) (aget p j)))
            off (* (long j) n-inputs)]
        (loop [i 0]
          (when (< i (alength x))
            (let [idx (+ off (aget x i))]
              (aset weights idx (+ (aget weights idx) delta)))
            (recur (inc i))))))
    p))

(defn accuracy
  "Fraction of examples whose argmax prediction equals the target."
  [readout examples]
  (let [total (count examples)
        correct (count (filter (fn [[x target]]
                                 (let [p (predict readout x)
                                       n (alength p)
                                       best (loop [j 0 bj 0 bv (- (Double/MAX_VALUE))]
                                              (if (< j n)
                                                (if (> (aget p j) bv) (recur (inc j) j (aget p j)) (recur (inc j) bj bv))
                                                bj))]
                                   (= best (long target))))
                               examples))]
    (if (pos? total) (/ (double correct) (double total)) 0.0)))
