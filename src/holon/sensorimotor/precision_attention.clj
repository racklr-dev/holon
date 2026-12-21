(ns holon.sensorimotor.precision-attention
  "Continuous precision-gain attention helpers: calibrated region/belief
  precision-norm plus pure pre/post predictive KL surprise. Belief functions
  are resolved lazily to keep this optional path decoupled from the region
  call graph."
  (:require [holon.agent.attention :as attention]))

(set! *unchecked-math* true)

(def ^:private belief-fns
  (delay {:precision-norm (requiring-resolve 'holon.region.belief/precision-norm)
          :predictive-probs (requiring-resolve 'holon.region.belief/predictive-probs)}))

(defn- precision-norm [node]
  ((:precision-norm @belief-fns) node))

(defn- predictive-probs [node]
  ((:predictive-probs @belief-fns) node))

(defn- channel-mean-precision [channels]
  (let [ps (mapv #(double (precision-norm %)) (vals (or channels {})))]
    (if (seq ps)
      (/ (reduce + 0.0 ps) (double (count ps)))
      0.0)))

(defn- channel-kl-surprise [old-channels channels]
  (let [ks (filter (fn [cid]
                     (let [a (get old-channels cid) b (get channels cid)]
                       (and a b
                            (= (count (predictive-probs a))
                               (count (predictive-probs b))))))
                   (keys channels))]
    (if (seq ks)
      (/ (reduce + 0.0
                 (for [cid ks]
                   (attention/kl-surprise
                    (predictive-probs (get old-channels cid))
                    (predictive-probs (get channels cid)))))
         (double (count ks)))
      0.0)))

(defn- region-entry [old-channels channels]
  {:precision (channel-mean-precision channels)
   :surprise (channel-kl-surprise old-channels channels)})

(defn attention-maps [ctx]
  (let [regions (get-in ctx [:regions :regions] {})
        old-regions (get-in ctx [:runtime :regions :regions] {})
        per (into {}
                  (for [[rid r] regions]
                    [rid (region-entry
                          (get-in old-regions [rid :channels] {})
                          (:channels r {}))]))
        ps (mapv :precision (vals per))
        ss (mapv :surprise (vals per))]
    {:regions per
     :precision (into {} (map (fn [[rid v]] [rid (:precision v)]) per))
     :surprise (into {} (map (fn [[rid v]] [rid (:surprise v)]) per))
     :block-precision (if (seq ps) (apply max ps) 0.0)
     :block-surprise (if (seq ss) (apply max ss) 0.0)}))

(defn attention-opts [config ctx]
  (when (:precision-salience? config)
    (let [pm (attention-maps ctx)
          blocks (:block-order (:sensory-observation ctx))]
      {:precision-salience? true
       :precision (merge (into {} (for [bid blocks]
                                    [bid (:block-precision pm)]))
                         (:precision pm))
       :surprise (merge (into {} (for [bid blocks]
                                   [bid (:block-surprise pm)]))
                        (:surprise pm))})))

(defn gain-factor [config ctx]
  (if-not (:precision-gain? config)
    1.0
    (let [pm (attention-maps ctx)
          gains (mapv (fn [[_ v]] (attention/precision-gain (:precision v)
                                                            (:surprise v)))
                      (:regions pm))
          mean (if (seq gains)
                 (/ (reduce + 0.0 gains) (double (count gains)))
                 1.0)]
      (max 0.1 (min 2.0 mean)))))

(defn scale [config ctx value]
  (if (:precision-gain? config)
    (* (double value) (gain-factor config ctx))
    value))

(defn efe-opts [config ctx opts]
  (if-not (:precision-gain? config)
    opts
    (assoc opts :risk-weight
           (* (double (or (:risk-weight opts) 1.0))
              (gain-factor config ctx)))))
