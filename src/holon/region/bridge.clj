(ns holon.region.bridge
  "Generic BeliefSignal schema validation and opt-in RegionBeliefBridge
  pub/sub relay. Disabled path is a no-op returning identical state."
  (:require [holon.region.schema :as schema]))

(def signal-version 1)
(def required-keys
  [:signal-version :id :source-kind :source-id :epoch :event-index :channel-id
   :kind :distribution :mean :variance :precision :confidence :calibrated?
   :n-samples :calibration :regime :provenance :safety])
(def source-kinds #{:column :region :lattice :decision-head})
(def kinds #{:count :binary :categorical :binned :continuous :outcome :proposal})

(defn valid-signal? [s]
  (and (map? s)
       (= 1 (:signal-version s))
       (every? #(contains? s %) required-keys)
       (contains? source-kinds (:source-kind s))
       (contains? kinds (:kind s))
       (map? (:distribution s))
       (map? (:epoch s))
       (number? (:mean s)) (number? (:variance s))
       (number? (:precision s)) (number? (:confidence s))
       (boolean? (:calibrated? s))
       (integer? (:n-samples s)) (>= (long (:n-samples s)) 0)
       (map? (:calibration s))
       (map? (:regime s))
       (map? (:provenance s))
       (map? (:safety s))))

(defn validate-signal [s]
  (when-not (valid-signal? s)
    (throw (ex-info "invalid BeliefSignal"
                    {:error :invalid-belief-signal
                     :missing (vec (remove #(contains? s %) required-keys))})))
  s)

(defn make-bridge
  ([] (make-bridge {:enabled? false}))
  ([{:keys [enabled?]}]
   {:enabled? (boolean enabled?)
    :subscribers {}
    :signals []
    :events []
    :actions []
    :efference []
    :outcomes []
    :published 0}))

(defn disabled? [bridge] (not (:enabled? bridge)))

(defn subscribe [bridge topic handler-id]
  (if (disabled? bridge)
    bridge
    (update-in bridge [:subscribers topic] (fnil conj #{}) handler-id)))

(defn publish-signal
  "Publish a BeliefSignal at committed batch cadence. Disabled: no-op identity."
  [bridge signal]
  (if (disabled? bridge)
    bridge
    (let [s (validate-signal signal)]
      (-> bridge
          (update :signals conj s)
          (update :published inc)))))

(defn publish-actions
  "Generic action/efference committed in the same batch before consumer update."
  [bridge {:keys [action efference outcome] :as record}]
  (if (disabled? bridge)
    bridge
    (cond-> bridge
      (contains? record :action) (update :actions conj action)
      (contains? record :efference) (update :efference conj efference)
      (contains? record :outcome) (update :outcomes conj outcome))))

(defn publish-event [bridge event]
  (if (disabled? bridge)
    bridge
    (update bridge :events conj event)))

(defn relay
  "Inert bidirectional relay between unified event loop and agent env loop.
  Returns {:bridge bridge' :agent-in :env-in} with generic records, no policy
  or arbiter integration."
  [bridge {:keys [from results signals actions]}]
  (if (disabled? bridge)
    {:bridge bridge :agent-in [] :env-in []}
    (let [signals (vec (or signals []))
          bridge (reduce publish-signal bridge signals)
          bridge (publish-actions bridge actions)
          payload (vec (or results []))]
      (case from
        :unified {:bridge bridge :agent-in (mapv (fn [s] {:signal s :source :unified}) signals)
                  :env-in (vec (or results []))}
        :agent {:bridge bridge :agent-in signals :env-in payload}
        {:bridge bridge :agent-in [] :env-in []}))))

(defn disabled-identical? [a b] (= a b))
