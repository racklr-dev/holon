(ns holon.agent.value
  "TD(0) critic over sparse features: V(s) = sum_i w_i x_i. The weight array
  is updated in place; `learn!` returns the TD error."
  (:refer-clojure :exclude [update]))

(set! *unchecked-math* true)

(defn make-critic
  ([n] (make-critic n {}))
  ([n {:keys [alpha gamma] :or {alpha 0.05 gamma 1.0}}]
   {:n (long n)
    :weights (double-array (long n))
    :alpha (double alpha)
    :gamma (double gamma)}))

(defn estimate
  "V(s) for sparse feature bits `phi`."
  ^double [{:keys [weights]} ^longs phi]
  (let [^doubles w weights]
    (loop [i 0 acc 0.0]
      (if (< i (alength phi))
        (recur (inc i) (+ acc (aget w (aget phi i))))
        acc))))

(defn td-error
  "r + gamma * (1 - done) * V(next) - V(s)."
  ^double [critic ^longs phi ^double reward ^longs next-phi done?]
  (let [v (estimate critic phi)
        vn (if done? 0.0 (estimate critic next-phi))
        gamma (double (:gamma critic))]
    (+ reward (- (* gamma vn) v))))

(defn learn!
  "One TD(0) update from s (phi), reward, next state (next-phi) and done?.
  Updates weights in place and returns the TD error."
  ^double [critic ^longs phi ^double reward ^longs next-phi done?]
  (let [delta (td-error critic phi reward next-phi done?)
        ^doubles w (:weights critic)
        alpha (double (:alpha critic))
        step (* alpha delta)
        n (alength phi)]
    (dotimes [i n]
      (let [idx (aget phi i)]
        (aset w idx (+ (aget w idx) step))))
    delta))
