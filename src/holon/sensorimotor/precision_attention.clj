(ns holon.sensorimotor.precision-attention
  "Continuous precision-gain attention helpers: calibrated region/channel
  belief precision-norm plus pure pre/post predictive KL surprise. Belief
  functions are resolved lazily to keep this optional path decoupled from the
  region call graph.

  Limitation: count channels (K=1) have predictive-probs [1.0] and
  precision-norm 1.0, so their KL surprise is identically zero and they cannot
  be differentiated by precision/surprise yet; they retain that documented
  neutral precision rather than contributing informative channel ranking."
  (:require [holon.agent.attention :as attention]))

(set! *unchecked-math* true)

(def ^:private belief-fns
  (delay {:precision-norm (requiring-resolve 'holon.region.belief/precision-norm)
          :predictive-probs (requiring-resolve 'holon.region.belief/predictive-probs)}))

(defn- precision-norm [node]
  ((:precision-norm @belief-fns) node))

(defn- predictive-probs [node]
  ((:predictive-probs @belief-fns) node))

(defn- channel-entry [old-channel channel]
  (let [pre (when old-channel (predictive-probs old-channel))
        post (predictive-probs channel)]
    {:precision (double (precision-norm channel))
     :surprise (if (and pre (= (count pre) (count post)))
                 (double (attention/kl-surprise pre post))
                 0.0)}))

(defn- channel-entries [regions old-regions]
  (into {}
        (for [[rid r] regions
              [cid node] (:channels r {})
              :let [old (get-in old-regions [rid :channels cid])]]
          [[rid cid] (channel-entry old node)])))

(defn- region-entry [entries rid]
  (let [es (mapv second
                 (filter (fn [[[r _] _]] (= r rid)) entries))]
    {:precision (if (seq es)
                  (/ (reduce + 0.0 (map :precision es)) (double (count es)))
                  0.0)
     :surprise (if (seq es)
                 (/ (reduce + 0.0 (map :surprise es)) (double (count es)))
                 0.0)}))

(defn- block-entry-map [blocks channel-entries region-entries]
  (let [blocks (vec blocks)
        channel-pool (vec (map (fn [[[_ cid] entry]]
                                 {:id cid :entry entry})
                               (sort-by (fn [[k _]] (pr-str k)) channel-entries)))
        region-pool (vec (map (fn [[rid entry]]
                                {:id rid :entry entry})
                              (sort-by (fn [[k _]] (pr-str k)) region-entries)))
        pool (if (seq channel-pool) channel-pool region-pool)
        n (count pool)]
    (if (or (zero? n) (empty? blocks))
      {}
      (into {}
            (for [[i bid] (map-indexed vector blocks)
                  :let [direct (some (fn [{:keys [id entry]}]
                                       (when (= bid id) entry))
                                     pool)
                        entry (or direct
                                  (:entry (nth pool (mod (long i) n))))]]
              [bid entry])))))

(defn attention-maps [ctx]
  (let [regions (get-in ctx [:regions :regions] {})
        old-regions (get-in ctx [:runtime :regions :regions] {})
        channels (channel-entries regions old-regions)
        per (into {}
                  (for [rid (keys regions)]
                    [rid (region-entry channels rid)]))
        ps (mapv :precision (vals per))
        ss (mapv :surprise (vals per))
        blocks (:block-order (:sensory-observation ctx))
        block-entries (block-entry-map blocks channels per)]
    {:regions per
     :channels channels
     :precision (into {} (map (fn [[rid v]] [rid (:precision v)]) per))
     :surprise (into {} (map (fn [[rid v]] [rid (:surprise v)]) per))
     :block-entries block-entries
     :block-precision (if (seq ps) (apply max ps) 0.0)
     :block-surprise (if (seq ss) (apply max ss) 0.0)}))

(defn attention-opts [config ctx]
  (when (:precision-salience? config)
    (let [pm (attention-maps ctx)
          blocks (:block-order (:sensory-observation ctx))
          entries (:block-entries pm)]
      {:precision-salience? true
       :precision (merge (into {} (for [bid blocks]
                                    [bid (double (or (get-in entries [bid :precision])
                                                     0.0))]))
                         (:precision pm))
       :surprise (merge (into {} (for [bid blocks]
                                   [bid (double (or (get-in entries [bid :surprise])
                                                    0.0))]))
                        (:surprise pm))})))

(defn gain-factor [config ctx]
  (if-not (:precision-gain? config)
    1.0
    (let [pm (attention-maps ctx)
          entries (if (seq (:channels pm))
                    (vals (:channels pm))
                    (vals (:regions pm)))
          gains (mapv (fn [v] (attention/precision-gain (:precision v)
                                                        (:surprise v)))
                      entries)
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
