(ns holon.readout
  "Online softmax readout over sparse binary inputs, the classifier in Cui,
  Ahmad & Hawkins (2016) section 3.4:

      a_j = sum_i w_ij x_i
      y_j = exp(a_j) / sum_k exp(a_k)
      delta w_ij = lambda * (z_j - y_j) * x_i

  Only active input bits contribute, so the update is local and sparse. The
  readout maps predicted/active cells or any SDR bits to a class distribution;
  it is trained one example at a time, online."
  (:refer-clojure :exclude [update])
  (:require [jolt.native :refer [native]]))

(set! *unchecked-math* true)

(defn make-readout
  "A readout with `n-classes` outputs over `n-inputs` sparse input bits.
  Weights live in a flat double-array (class-major) and are updated in
  place by `observe!`."
  [^long n-classes ^long n-inputs]
  {:n-classes n-classes
   :n-inputs n-inputs
   :weights (double-array (* n-classes n-inputs))})

(def ^:private long-array-class (Class/forName "[J"))

(defn- as-longs ^longs [x]
  (if (instance? long-array-class x) x (long-array (map long x))))

(defn- logits-region ^doubles [^long nc ^long ni ^longs x ^doubles w]
  (native ^{:specialize [nc ni] :max-variants 16} [^long nc ^long ni ^longs x ^doubles w]
    (let [nx (alength x)
          out (double-array nc)]
      (dotimes [j nc]
        (let [off (* j ni)]
          (loop [i 0 acc 0.0]
            (if (< i nx)
              (let [bit (aget x i)]
                (recur (inc i) (+ acc (aget w (+ off bit)))))
              (aset out j acc)))))
      out)))

(defn- softmax-region ^doubles [^long n ^doubles z]
  (native ^{:specialize [n]} [^long n ^doubles z]
    (let [ex (double-array n)
          mx (loop [i 0 m (- 1.7976931348623157E308)]
               (if (< i n)
                 (let [v (aget z i)]
                   (recur (inc i) (if (> v m) v m)))
                 m))
          total (loop [i 0 s 0.0]
                  (if (< i n)
                    (let [e (Math/exp (- (aget z i) mx))]
                      (aset ex i e)
                      (recur (inc i) (+ s e)))
                    s))]
      (dotimes [i n] (aset ex i (/ (aget ex i) total)))
      ex)))

(defn- predict-region ^doubles [^long nc ^long ni ^longs x ^doubles w]
  (native ^{:specialize [nc ni] :max-variants 16} [^long nc ^long ni ^longs x ^doubles w]
    (let [nx (alength x)
          out (double-array nc)]
      (dotimes [j nc]
        (let [off (* j ni)]
          (loop [i 0 acc 0.0]
            (if (< i nx)
              (let [bit (aget x i)]
                (recur (inc i) (+ acc (aget w (+ off bit)))))
              (aset out j acc)))))
      (let [mx (loop [i 0 m (- 1.7976931348623157E308)]
                 (if (< i nc)
                   (let [v (aget out i)]
                     (recur (inc i) (if (> v m) v m)))
                   m))
            total (loop [i 0 s 0.0]
                    (if (< i nc)
                      (let [e (Math/exp (- (aget out i) mx))]
                        (aset out i e)
                        (recur (inc i) (+ s e)))
                      s))]
        (dotimes [i nc] (aset out i (/ (aget out i) total))))
      out)))

(defn- observe-region ^doubles
  [^long nc ^long ni ^longs x ^doubles w ^long target ^double lambda]
  (native ^{:specialize [nc ni] :max-variants 16}
          [^long nc ^long ni ^longs x ^doubles w ^long target ^double lambda]
    (let [nx (alength x)
          p (double-array nc)]
      (dotimes [j nc]
        (let [off (* j ni)]
          (loop [i 0 acc 0.0]
            (if (< i nx)
              (let [bit (aget x i)]
                (recur (inc i) (+ acc (aget w (+ off bit)))))
              (aset p j acc)))))
      (let [mx (loop [i 0 m (- 1.7976931348623157E308)]
                 (if (< i nc)
                   (let [v (aget p i)]
                     (recur (inc i) (if (> v m) v m)))
                   m))
            total (loop [i 0 s 0.0]
                    (if (< i nc)
                      (let [e (Math/exp (- (aget p i) mx))]
                        (aset p i e)
                        (recur (inc i) (+ s e)))
                      s))]
        (dotimes [i nc] (aset p i (/ (aget p i) total))))
      (dotimes [j nc]
        (let [delta (* lambda (- (if (= j target) 1.0 0.0) (aget p j)))
              off (* j ni)]
          (loop [i 0]
            (if (< i nx)
              (let [idx (+ off (aget x i))]
                (aset w idx (+ (aget w idx) delta))
                (recur (inc i)))
              nil))))
      p)))

(defn logits
  "Raw class scores for sparse active input bits `x` (sorted long-array or seq)."
  ^doubles [{:keys [^long n-classes ^long n-inputs ^doubles weights]} x]
  (logits-region (long n-classes) (long n-inputs) (as-longs x) weights))

(defn softmax ^doubles [^doubles z]
  (softmax-region (long (alength z)) z))

(defn predict
  "Class probabilities for sparse input `x`."
  ^doubles [{:keys [^long n-classes ^long n-inputs ^doubles weights]} x]
  (predict-region (long n-classes) (long n-inputs) (as-longs x) weights))

(defn observe!
  "One online update towards `target` class with learning rate `lambda`
  (paper eq. 3.8). Returns the probabilities predicted before the update."
  [{:keys [^long n-classes ^long n-inputs ^doubles weights]} x ^long target ^double lambda]
  (observe-region (long n-classes) (long n-inputs) (as-longs x) weights
                  (long target) (double lambda)))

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
