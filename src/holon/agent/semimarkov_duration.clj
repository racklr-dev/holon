(ns holon.agent.semimarkov-duration
  "Gamma-Poisson sojourn duration nodes and duration discounting for the
  sparse Semi-Markov model."
  (:require [holon.agent.semimarkov-validation :as val]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(declare forget-duration)

(defn duration-node-default
  ([model] (duration-node-default model nil nil))
  ([model state oid]
   (let [{:keys [shape rate]} (:duration-prior model)
         group (get-in model [:group-duration-priors :group-of state])
         kind (get-in model [:options oid :kind])
         pooled (get-in model [:group-duration-priors :priors group kind])
         cap (double (:duration-prior-cap model 2.0))]
     {:shape (if pooled (min cap (double (:shape pooled))) (double shape))
      :rate (if pooled (min cap (double (:rate pooled))) (double rate))
      :prior-shape (double shape) :prior-rate (double rate)
      :observations 0})))

(defn duration-node
  "Gamma-Poisson duration node for (state, option); global or wing/kind pooled
  start when unseen, retaining the global conjugate prior metadata."
  [model state oid]
  (val/validate-model model)
  (val/check-option! model state oid)
  (or (get-in model [:durations [state oid]])
      (duration-node-default model state oid)))

(defn rate-mean [node]
  (when-not (map? node) (val/bad! "duration node must be a map" {:node node}))
  (/ (double (:shape node)) (double (:rate node))))

(defn rate-variance [node]
  (let [a (double (:shape node)) b (double (:rate node))]
    (/ a (* b b))))

(defn duration-predictive-mean [node]
  (+ 1.0 (rate-mean node)))

(defn duration-predictive-variance [node]
  (let [a (double (:shape node)) b (double (:rate node))]
    (/ (* a (+ b 1.0)) (* b b))))

(defn duration-mean
  ([node] (duration-predictive-mean node))
  ([model state oid] (duration-predictive-mean (duration-node model state oid))))

(defn duration-variance
  ([node] (duration-predictive-variance node))
  ([model state oid] (duration-predictive-variance (duration-node model state oid))))

(defn duration-upper-bound
  ([node] (duration-upper-bound node 2.0))
  ([node quantile]
   (when-not (and (canon/finite-number? quantile) (>= (double quantile) 0.0))
     (val/bad! "upper-bound quantile must be non-negative finite" {:quantile quantile}))
   (let [mu (duration-predictive-mean node)
         sd (Math/sqrt (duration-predictive-variance node))
         ub (long (Math/ceil (+ mu (* (double quantile) sd))))]
     (max 1 ub))))

(defn duration-discount-for [tau gamma]
  (when-not (and (canon/finite-number? tau) (>= (double tau) 1.0))
    (val/bad! "duration must be finite >= 1" {:duration tau}))
  (when-not (and (canon/finite-number? gamma) (<= 0.0 (double gamma) 1.0))
    (val/bad! "gamma must be in [0,1]" {:gamma gamma}))
  (Math/pow (double gamma) (double tau)))

(defn duration-discount
  ([node gamma] (duration-discount node gamma :expected))
  ([node gamma mode]
   (when-not (and (canon/finite-number? gamma) (<= 0.0 (double gamma) 1.0))
     (val/bad! "gamma must be in [0,1]" {:gamma gamma}))
   (when-not (contains? #{:expected :mean} mode)
     (val/bad! "duration discount mode must be :expected or :mean" {:mode mode}))
   (let [g (double gamma)]
     (cond
       (== g 1.0) 1.0
       (== g 0.0) 0.0
       (= mode :mean) (Math/pow g (duration-predictive-mean node))
       :else (let [a (double (:shape node)) b (double (:rate node))]
               (* g (Math/pow (/ b (- (+ b 1.0) g)) a)))))))

(defn duration-cost
  "Action/option cost for a Gamma-Poisson duration node: base cost times
  predictive mean duration by default, or base cost unchanged with :none."
  ([node cost] (duration-cost node cost :mean))
  ([node cost mode]
   (when-not (canon/finite-number? cost)
     (val/bad! "duration cost must be finite" {:cost cost}))
   (when-not (contains? #{:mean :none} mode)
     (val/bad! "duration cost mode must be :mean or :none" {:mode mode}))
   (if (= mode :none)
     (double cost)
     (* (double cost) (duration-predictive-mean node)))))

(defn update-duration-node [node tau]
  (let [node (val/validate-duration-node node [:duration] nil)
        k (- (double tau) 1.0)]
    {:shape (+ (double (:shape node)) k)
     :rate (+ (double (:rate node)) 1.0)
     :prior-shape (double (:prior-shape node))
     :prior-rate (double (:prior-rate node))
     :observations (inc (long (:observations node 0)))}))

(defn update-duration [model state oid tau]
  (val/validate-model model)
  (val/check-option! model state oid)
  (when-not (and (canon/finite-number? tau) (>= (double tau) 1.0))
    (val/bad! "duration must be finite >= 1" {:duration tau}))
  (let [k [state oid]
        r (double (:forget model))
        node0 (or (get-in model [:durations k]) (duration-node-default model state oid))
        node1 (if (== r 1.0) node0 (forget-duration node0 r))
        node2 (update-duration-node node1 tau)]
    (assoc-in model [:durations k] node2)))

(defn forget-duration [node factor]
  (val/validate-duration-node node [:duration] nil)
  (let [r (val/check-factor factor "duration forget")
        a0 (double (:prior-shape node))
        b0 (double (:prior-rate node))
        a (double (:shape node))
        b (double (:rate node))
        obs (long (:observations node 0))]
    (if (== r 1.0)
      node
      {:shape (+ a0 (* r (- a a0)))
       :rate (+ b0 (* r (- b b0)))
       :prior-shape a0
       :prior-rate b0
       :observations (long (Math/round (* r (double obs))))})))

(defn shock-duration [node factor]
  (forget-duration node factor))

(defn merge-durations [a b]
  (val/validate-duration-node a [:duration-a] nil)
  (val/validate-duration-node b [:duration-b] nil)
  (when-not (and (== (double (:prior-shape a)) (double (:prior-shape b)))
                 (== (double (:prior-rate a)) (double (:prior-rate b))))
    (val/bad! "cannot merge duration nodes with different priors" {:a a :b b}))
  (let [a0 (double (:prior-shape a)) b0 (double (:prior-rate a))]
    {:shape (+ (double (:shape a)) (double (:shape b)) (- a0))
     :rate (+ (double (:rate a)) (double (:rate b)) (- b0))
     :prior-shape a0 :prior-rate b0
     :observations (+ (long (:observations a 0)) (long (:observations b 0)))}))
