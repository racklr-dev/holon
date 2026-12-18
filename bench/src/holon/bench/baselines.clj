(ns holon.bench.baselines
  "Simple online baselines for sequence modelling: an add-one smoothed bigram
  transition model (the thing context memory must beat on context-dependent
  streams)."
  (:refer-clojure :exclude [update]))

(set! *unchecked-math* true)

(defn bigram
  "An empty bigram model for vocabulary size `vocab`; counts start at 1
  (Laplace smoothing)."
  [^long vocab]
  {:vocab vocab :counts {}})

(defn- counts-for ^doubles [{:keys [^long vocab counts]} ctx]
  (or (get counts ctx)
      (let [a (double-array vocab)] (dotimes [i vocab] (aset a i 1.0)) a)))

(defn bigram-observe!
  "Count transition ctx -> y in place; returns the model."
  [model ^long ctx ^long y]
  (let [V (long (:vocab model))
        a (counts-for model ctx)]
    (aset a y (+ (aget a y) 1.0))
    (assoc-in model [:counts ctx] a)))

(defn bigram-probs ^doubles [model ^long ctx]
  (let [V (long (:vocab model))
        a (counts-for model ctx)
        total (loop [i 0 s 0.0] (if (< i V) (recur (inc i) (+ s (aget a i))) s))
        out (double-array V)]
    (dotimes [i V] (aset out i (/ (aget a i) total)))
    out))

(defn bigram-fit
  "Fit a bigram on `sequences` (vector of token vectors)."
  [sequences vocab]
  (reduce (fn [m seq]
            (let [v (vec seq)]
              (reduce (fn [m i]
                        (bigram-observe! m (long (nth v i)) (long (nth v (inc i)))))
                      m (range (dec (count v))))))
          (bigram vocab) sequences))

(defn bigram-evaluate
  "Mean next-token log loss and accuracy of a bigram on sequences, context =
  previous token."
  [model sequences]
  (let [V (long (:vocab model))
        res (for [seq sequences
                  :let [v (vec seq)]
                  i (range (dec (count v)))
                  :let [ctx (long (nth v i))
                        y (long (nth v (inc i)))
                        p (bigram-probs model ctx)]]
              {:loss (- (Math/log (Math/max 1e-300 (aget p y))))
               :correct (if (= y (let [am (loop [j 0 bj 0 bv (- (Double/MAX_VALUE))]
                                           (if (< j V)
                                             (if (> (aget p j) bv) (recur (inc j) j (aget p j)) (recur (inc j) bj bv))
                                             bj))]
                                       am)) 1 0)})
        n (count res)]
    (if (zero? n)
      {:loss 0.0 :accuracy 0.0 :n 0}
      {:loss (/ (reduce + (map :loss res)) (double n))
       :accuracy (/ (double (reduce + (map :correct res))) (double n))
       :n n})))
