(ns bnm-scenario.interp
  "Shared scenario interpreter for two-phase parity testing. On the oracle
  classpath (bnm source only) `bnm.core` resolves to the real library; in
  the compat project it resolves to the Holon-backed facade. The same ops
  produce the same EDN artifact either way. Model state is treated as
  bnm-visible wrapper fields plus public API results."
  (:require [bnm.core :as bnm]
            [clojure.edn :as edn]
            [clojure.java.io :as io]))

(defn- canonical-map [m]
  (into (sorted-map) (or m {})))

(defn- canonical-pending [pending]
  (into (sorted-map)
        (for [[b v] (or pending {})]
          [b (cond-> (into {}
                           (for [[source recs] (dissoc v :coverage)]
                             [source (mapv vec recs)]))
               (:coverage v)
               (assoc :coverage
                      (into {}
                            (for [[source days] (:coverage v)]
                              [source (vec (sort days))]))))])))

(defn- canonical-volumes [v]
  (when v
    {:epoch (:epoch v)
     :units (canonical-map (:units v))}))

(defn- canonical-structure [st]
  (when st
    {:tracked (into (sorted-map)
                    (for [[k v] (:tracked st)]
                      [k (vec (sort v))]))
     :nodes (mapv #(select-keys % [:id :level :parents :neighbors :children])
                  (:nodes st))}))

(defn- track-summary [tr]
  (when tr
    {:period (:period tr)
     :hist-count (count (:hist tr))
     :clim-count (count (:clim tr))
     :forecast-periods (vec (sort (keys (:forecasts tr))))
     :record-periods (mapv :period (:record tr))}))

(defn state-view
  "bnm-visible state fields canonicalized for EDN equality/inspection."
  [m]
  (when m
    {:bin (:bin m)
     :pending (canonical-pending (:pending m))
     :exposure (canonical-map (:exposure m))
     :volumes (canonical-volumes (:volumes m))
     :structure (canonical-structure (:structure m))
     :node-count (count (get-in m [:structure :nodes]))
     :stats-bins (get-in m [:stats :bins])
     :calibration? (boolean (:calibration m))
     :spread-keys (vec (sort-by str (keys (:spread m))))
     :track (track-summary (:track m))}))

(def ^:private dcls (Class/forName "[D"))
(def ^:private jcls (Class/forName "[J"))
(def ^:private icls (Class/forName "[I"))

(defn canon
  "Recursively convert primitive arrays to vectors and maps/sets to plain
  EDN-friendly structures for artifact comparison."
  [x]
  (cond
    (instance? dcls x) (vec (for [i (range (alength ^doubles x))] (aget ^doubles x i)))
    (instance? jcls x) (vec (for [i (range (alength ^longs x))] (aget ^longs x i)))
    (instance? icls x) (vec (for [i (range (alength ^ints x))] (aget ^ints x i)))
    (map? x) (into {} (for [[k v] x] [(canon k) (canon v)]))
    (set? x) (into #{} (map canon x))
    (sequential? x) (mapv canon x)
    :else x))

(defn model-snapshot
  "Deep bnm-visible model fields canonicalized for snapshot parity checks."
  [m]
  (let [sv (state-view m)]
    {:config (canon (:config m))
     :bin (:bin m)
     :pending (:pending sv)
     :exposure (:exposure sv)
     :volumes (:volumes sv)
     :structure (:structure sv)
     :track (canon (:track m))
     :calibration (canon (:calibration m))
     :spread (canon (:spread m))
     :pool (canon (:pool m))}))

(defn- run-op [store m outlooks op]
  (case (:op op)
    :create {:model (bnm/create (:config op))}
    :add-events {:model (bnm/add-events m (:source op) (:events op))}
    :add-coverage {:model (bnm/add-coverage m (:source op) (:days op))}
    :flush-bins {:model (bnm/flush-bins m)}
    :restructure {:model (bnm/restructure m)}
    :save! {:model (bnm/save! store m)}
    :load {:model (bnm/load store)}
    :outlook (let [rows (bnm/outlook m (:opts op))]
               {:model m
                :outlooks (assoc outlooks (or (:save-as op) (:id op)) rows)
                :output {:outlook rows}})
    :record {:model m :output {:record (bnm/record m)}}
    :period-eve? {:model m :output {:period-eve? (bnm/period-eve? m)}}
    :register {:model (bnm/register m (get outlooks (:of op)))}
    :risks {:model m
            :output {:risks (bnm/risks (get outlooks (:of op))
                                       :channel (get-in op [:kwargs :channel] :violence)
                                       :n (get-in op [:kwargs :n] 20))}}
    :connections {:model m
                  :output {:connections (bnm/connections m (:node op) (:channel op)
                                                       :n (or (:n op) 10))}}
    :label {:model m
            :output {:labels (into (sorted-map)
                                   (for [id (:ids op)] [id (bnm/label id)]))}}
    :drivers {:model m
              :output {:drivers (bnm/drivers store (:node op) (:channel op)
                                             :n (or (:n op) 10))}}
    :snapshot {:model m}
    (throw (ex-info "unknown scenario op" {:op (:op op)}))))

(defn run
  "Execute scenario ops against whatever bnm.core is on the classpath and
  `store` (a bnm.store/ModelStore). Returns an EDN-friendly artifact:
  {:scenario name :steps [recorded results...] :final-state ...}."
  [scenario store]
  (loop [ops (seq (:ops scenario))
         m nil
         outlooks {}
         steps []]
    (if-not ops
      {:scenario (:name scenario)
       :steps steps}
      (let [op (first ops)
            res (run-op store m outlooks op)
            op-result (:output res)
            state? (boolean (:state? op))
            include? (or state? op-result (= :snapshot (:op op)))
            step (when include?
                   (cond-> {:op (:op op)}
                     (:id op) (assoc :id (:id op))
                     state? (assoc :state (state-view (:model res)))
                     op-result (merge op-result)))
            step (if (and (= :snapshot (:op op)) (not state?))
                   (assoc step :state (state-view (:model res)))
                   step)]
        (recur (next ops)
               (:model res)
               (or (:outlooks res) outlooks)
               (if step (conj steps step) steps))))))

(defn write-artifact! [path artifact]
  (io/make-parents path)
  (spit path (pr-str artifact))
  nil)

(defn read-artifact [path]
  (edn/read-string (slurp path)))
