(ns doom.env
  "Generic Env implementation over the Python ViZDoom sidecar plus a pure
  in-Jolt toy observation path for tests. The sidecar speaks line-delimited
  JSON; the adapter classifies raw state into generic agent observations."
  (:require [clojure.data.json :as json]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.actions :as actions]
            [doom.classify :as classify]
            [holon.agent.env :as env]))

(def ^:private default-python
  (let [cands ["demos/doom/.venv/bin/python" ".venv/bin/python"
               "../../demos/doom/.venv/bin/python"]]
    (or (first (filter #(.exists (io/file %)) cands)) "python3")))

(def ^:private default-sidecar
  (let [cands ["demos/doom/sidecar/doom_env.py" "sidecar/doom_env.py"
               "../../demos/doom/sidecar/doom_env.py"]]
    (or (first (filter #(.exists (io/file %)) cands))
        "demos/doom/sidecar/doom_env.py")))

(defn python-bin [config]
  (or (:python config)
      (System/getenv "DOOM_PYTHON")
      default-python))

(defn sidecar-path [config]
  (or (:sidecar config) (System/getenv "DOOM_SIDECAR") default-sidecar))

(defn start-process [config]
  (let [argv [(python-bin config) "-u" (sidecar-path config)]
        pb (doto (java.lang.ProcessBuilder. argv)
             (.redirectErrorStream false))
        proc (.start pb)]
    {:proc proc
     :writer (java.io.PrintWriter. (.getOutputStream proc) true)
     :reader (java.io.BufferedReader. (java.io.InputStreamReader. (.getInputStream proc)))
     :lock (Object.)}))

(defn- send! [{:keys [writer reader lock]} cmd]
  (locking lock
    (.println writer (json/write-str cmd))
    (.flush writer)
    (let [line (.readLine reader)]
      (when-not line
        (throw (ex-info "doom sidecar closed unexpectedly" {:cmd (:cmd cmd)})))
      (let [reply (json/read-str line :key-fn keyword)]
        (when (false? (:ok reply))
          (throw (ex-info (str "doom sidecar error: " (:error reply)) {:cmd cmd})))
        reply))))

(defn raw-step!
  "Send one raw step command to the sidecar without classifying; used by
  latency breakdown measurements and sidecar protocol tests."
  [env actions-map]
  (send! (:p env) {:cmd "step" :actions actions-map}))

(defn close! [{:keys [proc] :as p}]
  ;; Ask the sidecar to close ViZDoom cleanly; destroying the Python process
  ;; without this leaves the native vizdoom child running as an orphan.
  (try
    (send! p {:cmd "close"})
    (try
      (.waitFor proc)
      (catch Exception _ nil))
    (catch Exception _ nil))
  (try
    (.destroy proc)
    (catch Exception _ nil))
  nil)

(defn shaping-for
  "Sum of scenario event shaping rewards for classified `events`."
  [config events]
  (let [er (:event-rewards config {})]
    (reduce + 0.0
            (for [ev [:hit :kill :damage-dealt :damage-taken
                      :health-pickup :ammo-pickup]
                  :when (contains? (set events) ev)]
              (double (get er ev 0.0))))))

(defn reward-for
  "Internal learning reward: raw simulator reward plus event shaping, or
  shaping only when a scenario explicitly opts into :reward-mode :shaped-only."
  [config raw-reward events]
  (let [shaping (shaping-for config events)]
    (if (= :shaped-only (:reward-mode config))
      shaping
      (+ (double raw-reward) shaping))))

(defn feedback-for
  "Teacher feedback valence carried by the env step result: kill signal when
  the scenario runs with :teacher? true."
  [config events]
  (if (and (:teacher? config) (contains? (set events) :kill))
    1.0
    0.0))

(defrecord SidecarEnv [p config groups prev latest-raw]
  env/Env
  (reset-env [_]
    (let [pixels? (boolean (:pixels-only config))
          raw (send! p (cond-> {:cmd "reset"
                                :scenario (or (:cfg config) "basic.cfg")
                                :seed (or (:seed config) 1)
                                :frame_skip (or (:frame-skip config) 4)
                                :mode (or (:mode config) "sync")
                                :labels (not pixels?)
                                :objects (not pixels?)
                                :pixels pixels?}
                         (:pixels-grid config)
                         (assoc :pixels_grid (:pixels-grid config))))]
      (reset! latest-raw raw)
      (reset! prev nil)
      (let [obs (classify/observe raw config nil)]
        (reset! prev (classify/record-observation obs))
        obs)))
  (step-env [_ action]
    (let [amap (actions/actions-map groups action)
          jactions (into {} (for [[g v] amap]
                              [(name g) (if (keyword? v) (name v) v)]))
          raw (send! p {:cmd "step" :actions jactions})
          raw-reward (double (:reward raw 0.0))
          done? (boolean (:done raw false))
          obs (classify/observe raw config @prev)
          events (:events obs #{})
          shaping (shaping-for config events)
          reward (reward-for config raw-reward events)]
      (reset! latest-raw raw)
      (reset! prev (classify/record-observation obs))
      {:observation obs
       :reward reward
       :done? done?
       :feedback (feedback-for config events)
       :info {:raw-reward raw-reward
              :shaping shaping
              :events events
              :tics (:tics raw 0)
              :done-reason (:done_reason raw)
              :raw-vars (:vars raw {})
              :actions-map amap
              :total-reward (:total_reward raw)}})))

(defn sidecar-env
  "Env over the ViZDoom sidecar for one scenario config map. Call
  `close-env!` when done."
  [config]
  (->SidecarEnv (start-process config) config
                (actions/make-groups (:action-groups config))
                (atom nil) (atom nil)))

(defn close-env! [env]
  (when-let [p (:p env)] (close! p)))

(defn async-smoke!
  "Run the sidecar ASYNC_PLAYER smoke command and return its JSON reply."
  [config opts]
  (let [p (start-process config)]
    (try
      (send! p (merge {:cmd "async_smoke"
                       :scenario (or (:cfg config) "basic.cfg")
                       :seed (or (:seed config) 1)
                       :steps (or (:steps opts) 60)
                       :frame_skip (or (:frame-skip config) 4)}
                      (select-keys opts [:steps :seed])))
      (finally (close! p)))))

(defn toy-env
  "In-Jolt toy observation env for adapter/classification/agent tests: a
  small deterministic state sequence with items, scalars and events."
  [config]
  (let [st (atom {:step 0 :health 100.0 :ammo 50.0})
        groups (actions/make-groups (:action-groups config))
        obs-for (fn [{:keys [step health ammo]}]
                  (let [enemy-near? (even? step)
                        health-low? (< health 40.0)]
                    {:items
                     (cond-> {}
                       enemy-near?
                       (assoc :enemy-center-near
                              {:code (classify/item-code :enemy :center :near)
                               :salience 1.0 :novelty 1.0})
                       true
                       (assoc :health-left-far
                              {:code (classify/item-code :health :left :far)
                               :salience (if health-low? 1.0 0.2) :novelty 1.0}))
                     :scalars {:health health :ammo ammo :ammo-frac (/ ammo 50.0)
                               :threat (if enemy-near? 1 0)
                               :enemy-prox (if enemy-near? 1.0 0.0)
                               :nearest-enemy-dist (if enemy-near? 0.0 1.0)}
                     :need-values {:health health :ammo (/ ammo 50.0)}
                     :phase (cond (< health 30.0) :retreat
                                  enemy-near? :combat :else :explore)
                     :targets {:enemy-bearing (if enemy-near? 0.0 0.8)
                               :enemy-sector (if enemy-near? :center :right)
                               :enemy-distance (if enemy-near? :near :far)
                               :health-bearing -0.6 :health-sector :left
                               :ammo-bearing nil :ammo-sector nil
                               :enemy-count (if enemy-near? 1 0)}
                     :tics (* 4 step)
                     :events (if (zero? step) #{:episode-start} #{})}))]
    (reify env/Env
      (reset-env [_]
        (reset! st {:step 0 :health 100.0 :ammo 50.0})
        (obs-for @st))
      (step-env [_ action]
        (let [{:keys [step health ammo]} @st
              amap (actions/actions-map groups action)
              fire? (= :on (:fire amap))
              st' {:step (inc step)
                   :health (if (and fire? (< health 100.0)) (+ health 5.0) health)
                   :ammo (if fire? (max 0.0 (- ammo 2.0)) ammo)}
              obs (obs-for st')]
          (reset! st st')
          {:observation obs
           :reward (if (and fire? (even? step)) 1.0 0.0)
           :done? false
           :info {:actions-map amap}})))))
