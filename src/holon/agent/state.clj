(ns holon.agent.state
  "EDN-safe persistence of a holon.agent.loop agent state.

  Captures every agent field including mutable policy/critic/attention/
  modulator state, pending observations and RNG state, with primitive arrays
  encoded as typed EDN maps. The environment instance is host-owned and not
  serialized: pass a fresh/restored Env to `load-agent`. Loading a state
  saved mid-episode and continuing produces bit-exact actions, rewards and
  state when the host restores its environment state as well."
  (:require [clojure.edn :as edn]
            [holon.agent.arbiter :as arbiter]
            [holon.agent.policy :as policy]
            [holon.agent.q :as q]
            [holon.agent.value :as value]
            [holon.store :as store]))

(def format-version 1)
(def state-format (keyword "holon-agent-state" (str "v" format-version)))

(def ^:private dcls (Class/forName "[D"))
(def ^:private jcls (Class/forName "[J"))
(def ^:private icls (Class/forName "[I"))

(defn encode
  "Recursively turn primitive arrays into typed maps and sequences into
  vectors, producing EDN-printable plain data."
  [x]
  (cond
    (instance? dcls x)
    {:holon/array :double
     :values (vec (for [i (range (alength ^doubles x))] (aget ^doubles x i)))}
    (instance? jcls x)
    {:holon/array :long
     :values (vec (for [i (range (alength ^longs x))] (aget ^longs x i)))}
    (instance? icls x)
    {:holon/array :int
     :values (vec (for [i (range (alength ^ints x))] (aget ^ints x i)))}
    (map? x)
    (into {} (for [[k v] x] [(encode k) (encode v)]))
    (set? x)
    (into #{} (map encode x))
    (sequential? x)
    (mapv encode x)
    :else x))

(defn decode
  "Inverse of `encode`: rebuild typed primitive arrays."
  [x]
  (cond
    (and (map? x) (contains? x :holon/array))
    (let [vals (:values x)]
      (case (:holon/array x)
        :double (double-array (map double vals))
        :long (long-array (map long vals))
        :int (int-array (map int vals))
        (throw (ex-info "unknown encoded agent array type"
                        {:type (:holon/array x)}))))
    (map? x)
    (into {} (for [[k v] x] [(decode k) (decode v)]))
    (set? x)
    (into #{} (map decode) x)
    (sequential? x)
    (mapv decode x)
    :else x))

(defn agent-state
  "The agent's persistent state as plain EDN data (versioned). The :env
  object and :feature-fn function are host-owned; `:feature-fn?` records
  whether a feature function was set."
  [agent]
  {:format state-format
   :version format-version
   :rng (encode (:rng agent))
   :feature-fn? (some? (:feature-fn agent))
   :agent (encode (dissoc agent :env :rng :feature-fn))})

(defn- migrate-legacy-agent
  "Upgrade pre-c1t.6 v1 saved component trace maps/arbiter shapes in place-
  free copies during load. Current table/sparse maps are returned unchanged."
  [agent]
  (cond-> agent
    (contains? agent :policy) (update :policy policy/migrate-legacy-state)
    (contains? agent :critic) (update :critic value/migrate-legacy-state)
    (contains? agent :q-actor) (update :q-actor #(when % (q/migrate-legacy-state %)))
    (contains? agent :arbiter) (update :arbiter #(when % (arbiter/migrate-legacy-state %)))))

(defn load-agent
  "Build an agent from `state` (a map from `agent-state`, optionally after
  EDN round-trip) over host environment `env`. Options: :feature-fn (must
  be supplied when the saved agent had one). Legacy v1 trace maps/dense
  arbiter states are migrated on load preserving trace steps and values."
  ([state env] (load-agent state env nil))
  ([state env feature-fn]
   (when-not (and (map? state) (= state-format (:format state)))
     (throw (ex-info "unknown agent state format" {:format (:format state)})))
   (when-not (= format-version (:version state))
     (throw (ex-info "unsupported agent state version"
                     {:version (:version state)})))
   (when (and (:feature-fn? state) (nil? feature-fn))
     (throw (ex-info "saved agent used a :feature-fn; supply :feature-fn on load"
                     {})))
   (-> (decode (:agent state))
       migrate-legacy-agent
       (assoc :env env
              :rng (decode (:rng state))
              :feature-fn feature-fn))))

(defn state->edn [state] (pr-str state))
(defn edn->state [s] (edn/read-string s))

(defn save-agent!
  "Persist `agent` as the :agent-state part of a holon.store/ModelStore."
  [store agent]
  (store/write! store {:agent-state (agent-state agent)} [] [])
  agent)

(defn load-agent!
  "Load an agent from the :agent-state part of `store` over `env`, or nil
  when absent. Options: :feature-fn."
  ([store env] (load-agent! store env nil))
  ([store env feature-fn]
   (when-let [s (store/read-part store :agent-state)]
     (load-agent s env feature-fn))))
