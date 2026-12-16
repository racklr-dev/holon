(ns holon.bench.hawkes
  "Synthetic coupled multi-channel self-exciting streams (discrete-time
  Hawkes) for testing the lattice: nodes with base rates and directed links
  whose source history excites target channels through a matrix and decay.

  Each link's history follows the same definition as the model's history:

      h <- decay * h + (1 - decay) * y_source

  so a model node with a matching decay scale can recover the link's strength.
  Counts are Poisson(lambda) draws from augur.math's RNG."
  (:require [augur.math :as m]))

(defn- base-array ^doubles [bs ^long C]
  (let [b (double-array C)]
    (if (sequential? bs)
      (dotimes [c C] (aset b c (double (nth bs c))))
      (dotimes [c C] (aset b c (double bs))))
    b))

(defn- link-matrix ^doubles [mm ^long C]
  (let [a (double-array (* C C))]
    (if (sequential? (first mm))
      (dotimes [c C]
        (let [row (nth mm c)]
          (dotimes [c2 C]
            (aset a (+ (* (long c) C) c2) (double (nth row c2))))))
      (dotimes [i (* C C)] (aset a i (double (nth mm i)))))
    a))

(defn simulate
  "Simulate `n-bins` bins of a coupled Hawkes world.

  spec:
    {:channels C
     :nodes [{:id \"a\" :base [mu...]} ...]
     :links [{:from \"a\" :to \"b\" :decay 0.5 :matrix [[alpha c'->c] ...]} ...]}

  :matrix is indexed [target-channel][source-channel]. Returns {:bins
  [{id double-array} ...] :rates [...] :seed seed}."
  [{:keys [channels nodes links] :or {channels 1 links []}} n-bins seed]
  (let [C (long channels)
        g (m/rng seed)
        node-index (into {} (map-indexed (fn [i n] [(:id n) i]) nodes))
        node-vec (vec nodes)
        n (count node-vec)
        bases (mapv #(base-array (:base %) C) node-vec)
        ls (mapv (fn [link]
                   {:from (node-index (:from link))
                    :to (node-index (:to link))
                    :decay (double (:decay link 0.5))
                    :matrix (link-matrix (:matrix link) C)
                    :h (double-array C)})
                 links)]
    (loop [t 0 bins [] rates-log [] ls ls]
      (if (< t (long n-bins))
        (let [rates (mapv (fn [i]
                            (let [out (double-array C)
                                  ^doubles b (bases i)]
                              (System/arraycopy b 0 out 0 C)
                              out))
                          (range n))]
          (doseq [l ls]
            (let [^doubles tgt (rates (:to l))
                  ^doubles h (:h l)
                  ^doubles mat (:matrix l)]
              (dotimes [c C]
                (let [base (aget tgt c)]
                  (aset tgt c
                        (Math/max 0.0
                                  (loop [c2 0 acc base]
                                    (if (< c2 C)
                                      (recur (inc c2)
                                             (+ acc (* (aget mat (+ (* (long c) C) c2))
                                                       (aget h c2))))
                                      acc))))))))
          (let [ys (mapv (fn [i]
                           (let [^doubles rt (rates i)
                                 arr (double-array C)]
                             (dotimes [c C]
                               (aset arr c (double (m/poisson! g (aget rt c)))))
                             arr))
                         (range n))
                bin (into {} (for [i (range n)] [(:id (node-vec i)) (nth ys i)]))]
            (doseq [l ls]
              (let [d (:decay l)
                    ^doubles h (:h l)
                    ^doubles ysrc (ys (:from l))]
                (dotimes [c C]
                  (aset h c (+ (* d (aget h c)) (* (- 1.0 d) (aget ysrc c)))))))
            (recur (inc t) (conj bins bin) (conj rates-log rates) ls)))
        {:bins bins :rates rates-log :seed seed}))))
