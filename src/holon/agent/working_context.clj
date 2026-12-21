(ns holon.agent.working-context
  "Pure bounded EDN working context rebuilt from retrieved episodes. Overlay
  tables contain episode evidence only; live models are updated separately."
  (:require [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def default-capacity 32)

(defn- weight [entry]
  (double (max 1 (long (:repeat-count entry 1)))))

(defn- add-count [m k w]
  (assoc m k (+ (double (get m k 0.0)) (double w))))

(defn- action-key [entry]
  [(:state-id entry) (:action-or-option entry)])

(defn- next-state [entry]
  (or (get-in entry [:payload :to-micro])
      (get-in entry [:payload :next-state-id])
      (:state-id entry)))

(defn- accumulate-entry [tables entry]
  (let [w (weight entry)
        state (:state-id entry)
        akey (action-key entry)
        outcome (:outcome entry)
        next-state (next-state entry)
        exit (get-in entry [:payload :portal-exit])
        target (or (get-in entry [:payload :to-basin]) next-state)]
    (cond-> tables
      (and state (seq (:cue-sdr entry)))
      (update :emissions
              (fn [m]
                (let [m (or m {})]
                  (reduce (fn [m bit]
                            (update-in m [state :cue-counts] #(add-count (or % {}) bit w)))
                          (assoc-in m [state :observations]
                                    (+ w (double (get-in m [state :observations] 0.0))))
                          (:cue-sdr entry)))))

      (and state (some? (:action-or-option entry)))
      (update :transitions
              (fn [m] (update (or m {}) akey #(add-count (or % {}) next-state w))))

      (and state (some? (:action-or-option entry)) (some? outcome))
      (update :outcomes
              (fn [m] (update (or m {}) akey #(add-count (or % {}) outcome w))))

      (and state exit target)
      (update :portals
              (fn [m] (update (or m {}) [state target] #(add-count (or % {}) exit w))))

      (and state (some? (:action-or-option entry)))
      (update :durations
              (fn [m]
                (let [m (or m {})
                      total (* w (double (:duration entry 1.0)))
                      old (get m akey {})
                      total' (+ total (double (:total-duration old 0.0)))
                      observations (+ w (double (:observations old 0.0)))]
                  (assoc m akey {:total-duration total'
                                 :observations observations
                                 :mean (/ total' observations)}))))

      (and state (some? (:action-or-option entry)))
      (update :risks
              (fn [m]
                (let [m (or m {})]
                  (-> m
                      (update-in [akey :observations] #(+ w (double (or % 0.0))))
                      (update-in [akey :failures]
                                 #(+ (if (:failure? entry) w 0.0) (double (or % 0.0))))
                      (update-in [akey :damage]
                                 #(+ (* w (double (:damage entry 0.0)))
                                     (double (or % 0.0)))))))))))

(defn rebuild-overlay
  "Rebuild all episodic overlays from at most 32 entries. No store handle,
  arrays, atoms, functions, or host resources are retained in the result."
  ([entries] (rebuild-overlay entries {}))
  ([entries {:keys [capacity] :or {capacity default-capacity}}]
   (let [capacity (long capacity)
         entries (vec (take capacity entries))
         tables (reduce accumulate-entry {} entries)
         overlays (into {}
                        (keep (fn [[k v]] (when (seq v) [k v])))
                        tables)]
     {:entries entries
      :overlays overlays
      :blend-log-weights [0.0 0.0]
      :counters {:capacity capacity :entries (count entries)
                 :loaded (count entries)}})))

(defn canonical-context [context]
  (canon/canonical-edn context))
