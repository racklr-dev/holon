(ns holon.agent.state-discovery
  "Evidence-gated latent-state alias proposals over stable TM context.
  Base SP observations never allocate context states directly. A split requires
  sustained prediction error followed by a stable low-burst winner-cell cluster."
  (:refer-clojure :exclude [reset])
  (:require [clojure.edn :as edn]))

(def schema-version 1)

(def defaults
  {:high-burst-threshold 0.2
   :low-burst-threshold 0.05
   :error-persistence 4
   :stable-persistence 4
   :max-contexts-per-parent 4})

(defn- positive-int [k v]
  (when-not (and (integer? v) (pos? (long v)))
    (throw (ex-info "state discovery option must be a positive integer" {:option k :value v})))
  (long v))

(defn- probability [k v]
  (when-not (and (number? v) (<= 0.0 (double v) 1.0))
    (throw (ex-info "state discovery threshold must be in [0,1]" {:option k :value v})))
  (double v))

(defn make-state
  ([] (make-state {}))
  ([opts]
   (let [cfg (merge defaults opts)]
     (doseq [[k v] cfg]
       (case k
         (:high-burst-threshold :low-burst-threshold) (probability k v)
         (:error-persistence :stable-persistence :max-contexts-per-parent)
         (positive-int k v)
         (throw (ex-info "unknown state discovery option" {:option k}))))
     {:schema-version schema-version
      :type :state-discovery
      :config cfg
      :aliases {}})))

(defn- same-context [a b]
  (= (vec a) (vec b)))

(defn- fresh-entry [context high? low?]
  {:context-bits context
   :error-streak (if high? 1 0)
   :stable-count (if low? 1 0)
   :contexts #{}})

(defn- updated-entry [entry context high? low?]
  (if-not (same-context (:context-bits entry) context)
    (assoc (fresh-entry context high? low?)
           :contexts (set (:contexts entry)))
    (-> entry
        (assoc :error-streak (if high?
                               (inc (long (:error-streak entry 0)))
                               (long (:error-streak entry 0)))
               :stable-count (if low? (inc (long (:stable-count entry 0))) 0)))))

(defn- proposal-eligible? [state entry context]
  (let [cfg (:config state)
        contexts (set (:contexts entry))]
    (and (seq context)
         (>= (long (:error-streak entry 0))
             (long (:error-persistence cfg)))
         (>= (long (:stable-count entry 0))
             (long (:stable-persistence cfg)))
         (not (contains? contexts context))
         (< (count contexts) (long (:max-contexts-per-parent cfg))))))

(defn consider-alias
  "Return {:state updated-state :proposal optional-context-split}. The proposal
  is emitted once for each distinct stable context after persistent error.
  Repeated observations and high-burst/changing trajectories emit nothing."
  [state {:keys [parent-id context-bits burst-rate]}]
  (when-not (and (some? parent-id) (sequential? context-bits)
                 (number? burst-rate) (<= 0.0 (double burst-rate) 1.0))
    (throw (ex-info "invalid alias candidate"
                    {:parent-id parent-id :context-bits context-bits
                     :burst-rate burst-rate})))
  (let [context (vec (sort (distinct (map long context-bits))))
        high? (>= (double burst-rate)
                  (double (get-in state [:config :high-burst-threshold])))
        low? (<= (double burst-rate)
                 (double (get-in state [:config :low-burst-threshold])))
        entry0 (get-in state [:aliases parent-id]
                       (fresh-entry context high? low?))
        entry (updated-entry entry0 context high? low?)]
    (if (and low? (proposal-eligible? state entry context))
      (let [proposal {:kind :context-alias
                      :parent-id parent-id
                      :context-bits context}]
        {:state (assoc-in state [:aliases parent-id]
                          (-> entry
                              (update :contexts conj context)
                              (assoc :stable-count 0)))
         :proposal proposal})
      {:state (assoc-in state [:aliases parent-id] entry)
       :proposal nil})))

(defn snapshot [state]
  (edn/read-string (pr-str state)))


(defn merge-states
  "Fold retired alias evidence into survivor and remove retired parent IDs."
  [state survivor retired]
  (if (= survivor retired)
    state
    (let [a (get-in state [:aliases survivor])
          b (get-in state [:aliases retired])
          merged (when (or a b)
                   {:context-bits (vec (distinct (concat (:context-bits a)
                                                         (:context-bits b))))
                    :error-streak (max (long (:error-streak a 0))
                                       (long (:error-streak b 0)))
                    :stable-count (max (long (:stable-count a 0))
                                       (long (:stable-count b 0)))
                    :contexts (into (set (:contexts a #{})) (:contexts b #{}))})]
      (assoc state :aliases
             (cond-> (dissoc (:aliases state) retired)
               merged (assoc survivor merged))))))
