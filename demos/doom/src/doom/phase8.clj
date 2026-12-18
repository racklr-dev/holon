(ns doom.phase8
  "Phase 8 pixel encoder A/B runner. Runs E1 control (tiles), E2 conv
  front-end, E3 random-projection control on basic_pixels family scenarios
  (seeds 1-5 x 12 episodes, agent/linear-q/random), collects per-decision
  reporting stats, exact-rerun reproducibility, full-width latency, structured
  bit-identity check, paired-seed bootstrap intervals and gate arithmetic.
  Runs E4 no-pooling ablation only if E2 passes all five gates. Adapter code
  only; engine src/holon is untouched."
  (:require [clojure.data.json :as json]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [doom.agent :as agent]
            [doom.classify :as classify]
            [doom.env :as denv]
            [doom.run :as run]
            [doom.scenarios :as sc]
            [holon.agent.env :as env]
            [holon.rng :as rng]))

(def seeds [1 2 3 4 5])
(def episodes 12)
(def max-steps 75)
(def boot-reps 10000)
(def boot-seed 20261217)
(def default-out "results/phase8-pixel-encoder")

(def arms
  [{:arm "E1" :slug "e1-tiles" :label "E1 tiles control"
    :encoder :tiles :scenario-id :basic_pixels :config-hash "fnv1a32-f5a3d495"}
   {:arm "E2" :slug "e2-conv" :label "E2 conv front-end"
    :encoder :conv :scenario-id :basic_pixels_conv :config-hash "fnv1a32-84417dce"}
   {:arm "E3" :slug "e3-randproj" :label "E3 random-projection control"
    :encoder :randproj :scenario-id :basic_pixels_randproj :config-hash "fnv1a32-9f8b9132"}
   {:arm "E4" :slug "e4-nopool" :label "E4 no-pooling ablation"
    :encoder :nopool :scenario-id :basic_pixels_nopool :config-hash "fnv1a32-a1f87448"}])

(def policies [:agent :linear-q :random])

(defn- arm-by [a] (first (filter #(= a (:arm %)) arms)))

(defn- mean [xs]
  (if (seq xs) (/ (reduce + 0.0 (map double xs)) (double (count xs))) 0.0))

(defn- sd [xs]
  (if (> (count xs) 1)
    (let [m (mean xs)
          v (/ (reduce + 0.0 (map #(let [d (- (double %) m)] (* d d)) xs))
               (double (dec (count xs))))]
      (Math/sqrt v))
    0.0))

(defn- quantile [sorted p]
  (let [n (count sorted)]
    (if (pos? n)
      (double (nth sorted (max 0 (min (dec n) (long (Math/floor (* p (dec n))))))))
      0.0)))

(defn- sorted-vals [xs]
  (let [a (double-array (map double xs))]
    (java.util.Arrays/sort a)
    (vec (for [i (range (alength a))] (aget a i)))))

;; --- per-decision reporting stats (pre-reg reporting amendment) ---------------

(defn- init-stats []
  {:n 0 :threat 0 :bearing-n 0 :abs-bearings []
   :items-sum 0 :items-min Long/MAX_VALUE :items-max 0
   :bits-sum 0 :bits-min Long/MAX_VALUE :bits-max 0})

(defn- record-obs! [stats-atom obs]
  (when obs
    (let [threat (long (get-in obs [:scalars :threat] 0))
          bearing (get-in obs [:targets :enemy-bearing])
          items (:items obs {})
          ni (count items)
          bits (reduce + 0 (map #(count (:code %)) (vals items)))]
      (swap! stats-atom
             (fn [s]
               (-> s
                   (update :n inc)
                   (update :threat + (if (pos? threat) 1 0))
                   (cond-> (some? bearing)
                     (-> (update :bearing-n inc)
                         (update :abs-bearings conj (Math/abs (double bearing)))))
                   (update :items-sum + ni)
                   (update :items-min min (long ni))
                   (update :items-max max (long ni))
                   (update :bits-sum + bits)
                   (update :bits-min min (long bits))
                   (update :bits-max max (long bits))))))))

(defn- finalize-stats [s]
  (let [n (long (:n s))
        bs (sorted-vals (:abs-bearings s))]
    {:decisions n
     :threat-rate (if (pos? n) (/ (double (:threat s)) (double n)) 0.0)
     :bearing-nonnil-fraction (if (pos? n)
                                (/ (double (:bearing-n s)) (double n))
                                0.0)
     :abs-bearing {:n (count bs)
                   :mean (mean bs)
                   :median (quantile bs 0.5)
                   :p10 (quantile bs 0.1)
                   :p90 (quantile bs 0.9)
                   :min (if (seq bs) (first bs) 0.0)
                   :max (if (seq bs) (last bs) 0.0)}
     :active-items {:mean (if (pos? n) (/ (double (:items-sum s)) (double n)) 0.0)
                    :min (if (pos? n) (long (:items-min s)) 0)
                    :max (if (pos? n) (long (:items-max s)) 0)}
     :active-code-bits {:mean (if (pos? n) (/ (double (:bits-sum s)) (double n)) 0.0)
                        :min (if (pos? n) (long (:bits-min s)) 0)
                        :max (if (pos? n) (long (:bits-max s)) 0)}}))

(defrecord RecEnv [base last-obs stats]
  env/Env
  (reset-env [_]
    (let [o (env/reset-env base)]
      (reset! last-obs o)
      o))
  (step-env [_ action]
    (record-obs! stats @last-obs)
    (let [res (env/step-env base action)]
      (reset! last-obs (:observation res))
      res)))

(defn- run-seed-policy-raw [scenario policy seed]
  (let [stats (atom (init-stats))
        orig-sidecar denv/sidecar-env
        orig-close denv/close-env!]
    (with-redefs [denv/sidecar-env
                  (fn [cfg] (->RecEnv (orig-sidecar cfg) (atom nil) stats))
                  denv/close-env!
                  (fn [e] (orig-close (or (:base e) e)))]
      (let [r (if (= policy :agent)
                (run/run-agent scenario {:seed seed :episodes episodes
                                         :max-steps max-steps
                                         :attention? true :tm? true})
                (run/run-baseline scenario policy
                                  {:seed seed :episodes episodes
                                   :max-steps max-steps}))]
        {:episodes (:episodes r) :raw-stats @stats}))))

(defn- combine-raw-stats [stats-list]
  (let [n (reduce + 0 (map #(long (:n %)) stats-list))
        threat (reduce + 0 (map #(long (:threat %)) stats-list))
        bn (reduce + 0 (map #(long (:bearing-n %)) stats-list))
        bs (sorted-vals (vec (mapcat :abs-bearings stats-list)))
        items-sum (reduce + 0 (map #(long (:items-sum %)) stats-list))
        items-min (if (some #(pos? (long (:n %))) stats-list)
                    (reduce min (map #(if (pos? (long (:n %))) (long (:items-min %)) Long/MAX_VALUE) stats-list))
                    0)
        items-max (if (pos? n) (reduce max (map #(long (:items-max %)) stats-list)) 0)
        bits-sum (reduce + 0 (map #(long (:bits-sum %)) stats-list))
        bits-min (if (some #(pos? (long (:n %))) stats-list)
                   (reduce min (map #(if (pos? (long (:n %))) (long (:bits-min %)) Long/MAX_VALUE) stats-list))
                   0)
        bits-max (if (pos? n) (reduce max (map #(long (:bits-max %)) stats-list)) 0)]
    {:decisions n
     :threat-rate (if (pos? n) (/ (double threat) (double n)) 0.0)
     :bearing-nonnil-fraction (if (pos? n) (/ (double bn) (double n)) 0.0)
     :abs-bearing {:n (count bs)
                   :mean (mean bs)
                   :median (quantile bs 0.5)
                   :p10 (quantile bs 0.1)
                   :p90 (quantile bs 0.9)
                   :min (if (seq bs) (first bs) 0.0)
                   :max (if (seq bs) (last bs) 0.0)}
     :active-items {:mean (if (pos? n) (/ (double items-sum) (double n)) 0.0)
                    :min (long items-min)
                    :max (long items-max)}
     :active-code-bits {:mean (if (pos? n) (/ (double bits-sum) (double n)) 0.0)
                        :min (long bits-min)
                        :max (long bits-max)}}))

(defn- run-arm-policy [arm-scenario policy]
  (let [per-seed (vec (for [seed seeds]
                        (let [r (run-seed-policy-raw arm-scenario policy seed)
                              rr (run-seed-policy-raw arm-scenario policy seed)]
                          {:seed seed
                           :episodes (:episodes r)
                           :raw-stats (:raw-stats r)
                           :rerun-exact? (= (:episodes r) (:episodes rr))})))
        episodes (vec (mapcat :episodes per-seed))
        summaries (into {} (for [p per-seed
                                :let [s (run/summarize-episodes arm-scenario policy (:seed p) (:episodes p))]
                                :let [s (assoc s :mean-reward (mean (map :reward (:episodes p)))
                                               :reached (count (filter :reached? (:episodes p)))
                                               :mean-steps (mean (map :steps (:episodes p))))]]
                            [(:seed p) s]))
        pooled (let [s (run/summarize-episodes arm-scenario policy :pooled episodes)]
                 (assoc s :mean-reward (mean (map :reward episodes))
                        :reached (count (filter :reached? episodes))
                        :mean-steps (mean (map :steps episodes))
                        :per-seed summaries
                        :decision-stats (combine-raw-stats (map :raw-stats per-seed))))
        rerun-exact? (every? true? (map :rerun-exact? per-seed))]
    {:episodes episodes
     :summary pooled
     :rerun-exact? rerun-exact?}))

(defn- write-jsonl! [path rows]
  (io/make-parents path)
  (spit path (str (str/join "\n" (map json/write-str rows)) "\n")))

(defn- trial-path [out-dir slug policy]
  (str out-dir "/" slug "-" (name policy) ".jsonl"))

(defn- run-arm! [out-dir arm]
  (let [scenario (sc/load-scenario (:scenario-id arm))
        results
        (into {}
              (for [policy policies]
                (let [r (run-arm-policy scenario policy)]
                  (write-jsonl! (trial-path out-dir (:slug arm) policy)
                                (:episodes r))
                  [policy r])))]
    {:arm (:arm arm) :slug (:slug arm) :label (:label arm)
     :encoder (:encoder arm) :scenario-id (:scenario-id arm)
     :config-hash (:config-hash scenario)
     :policies results
     :rerun-exact? (every? true? (map :rerun-exact? (vals results)))}))

;; --- bootstraps --------------------------------------------------------------

(defn- per-seed-means [arm-result policy]
  (let [s (get-in arm-result [:policies policy :summary :per-seed])]
    (mapv #(get-in s [% :mean-reward]) seeds)))

(defn- paired-bootstrap [a-scores b-scores]
  (let [diffs (mapv - a-scores b-scores)
        n (count diffs)
        g (rng/make-rng boot-seed)
        boots (double-array boot-reps)]
    (dotimes [i boot-reps]
      (let [s (loop [k 0 acc 0.0]
                (if (< k n)
                  (recur (inc k) (+ acc (double (nth diffs (rng/next-int! g n)))))
                  acc))]
        (aset boots i (/ s (double n)))))
    (let [sorted (java.util.Arrays/copyOf boots boot-reps)
          _ (java.util.Arrays/sort sorted)
          qf (fn [p] (aget sorted (max 0 (min (dec boot-reps)
                                              (long (Math/floor (* p (dec boot-reps))))))))]
      {:mean (mean diffs)
       :lo (qf 0.025)
       :hi (qf 0.975)
       :per-seed diffs
       :reps boot-reps :seed boot-seed})))

(defn- all-bootstraps [results]
  (let [by-arm (into {} (map (fn [r] [(:arm r) r]) results))
        pairs [["E2" "E1"] ["E3" "E1"] ["E2" "E3"]
               ["E4" "E1"] ["E4" "E2"] ["E4" "E3"]]
        pairs (filter (fn [[a b]] (and (contains? by-arm a) (contains? by-arm b)))
                      pairs)]
    (vec
     (for [policy [:agent :linear-q]
           [a b] pairs
           :let [ra (get by-arm a) rb (get by-arm b)]]
       (assoc (paired-bootstrap (per-seed-means ra policy)
                                (per-seed-means rb policy))
              :a a :b b :policy policy
              :contrast (str a " - " b " (" (name policy) ")"))))))

(defn- random-contrasts [results]
  (let [by-arm (into {} (map (fn [r] [(:arm r) r]) results))
        rnd (per-seed-means (get by-arm "E1") :random)]
    (vec
     (for [policy [:agent :linear-q]
           arm ["E1" "E2" "E3" "E4"]
           :let [r (get by-arm arm)]
           :when r]
       (assoc (paired-bootstrap (per-seed-means r policy) rnd)
              :a arm :b :random :policy policy
              :contrast (str arm " - random (" (name policy) ")"))))))

;; --- latency ----------------------------------------------------------------

(defn- latency-scenarios []
  [(arm-by "E1") (arm-by "E2") (arm-by "E3")])

(defn- latency-for-arm [arm]
  (let [scenario (sc/load-scenario (:scenario-id arm))
        res (run/measure-latency scenario {:steps 1200 :seed 1 :frame-skip 4})]
    {:arm (:arm arm) :slug (:slug arm) :label (:label arm)
     :scenario-id (:scenario-id arm)
     :feature-width (:feature-width res)
     :steps (:steps res) :decisions (:decisions res) :resets (:resets res)
     :e2e (:e2e res) :sidecar (:sidecar res) :classify (:classify res)
     :action-encode (:action-encode res) :env (:env res) :agent (:agent res)
     :reset-ms (:reset-ms res)}))

(defn- latency-lines [lat]
  (let [e (:e2e lat)]
    (str (format "%-3s %-22s scenario %s feature-width %d steps %d decisions %d resets %d\n"
                 (:arm lat) (:label lat) (name (:scenario-id lat))
                 (long (:feature-width lat)) (long (:steps lat))
                 (long (:decisions lat)) (long (:resets lat)))
         (format "    end-to-end median %.3f ms p95 %.3f ms p99 %.3f ms mean %.3f ms max %.3f ms\n"
                 (double (:median e)) (double (:p95 e)) (double (:p99 e))
                 (double (:mean e)) (double (:max e)))
         (format "    sidecar JSON+decode median %.3f ms p99 %.3f ms | classify median %.3f ms p99 %.3f ms | action encode median %.3f ms p99 %.3f ms\n"
                 (double (get-in lat [:sidecar :median]))
                 (double (get-in lat [:sidecar :p99]))
                 (double (get-in lat [:classify :median]))
                 (double (get-in lat [:classify :p99]))
                 (double (get-in lat [:action-encode :median]))
                 (double (get-in lat [:action-encode :p99])))
         (format "    env-side total median %.3f ms p99 %.3f ms | agent compute median %.3f ms p99 %.3f ms%s\n"
                 (double (get-in lat [:env :median]))
                 (double (get-in lat [:env :p99]))
                 (double (get-in lat [:agent :median]))
                 (double (get-in lat [:agent :p99]))
                 (if-let [r (:reset-ms lat)]
                   (format " | reset median %.3f ms p99 %.3f ms" (double (:median r)) (double (:p99 r)))
                   "")))))

(defn- write-latency! [out-dir lats]
  (let [e2 (first (filter #(= "E2" (:arm %)) lats))
        med (get-in e2 [:e2e :median])
        p99 (get-in e2 [:e2e :p99])
        gate-ok (and med p99 (<= (double med) 2.0) (<= (double p99) 5.0))
        text (str "=== Phase 8 latency (basic_pixels family, agent, frame-skip 4, seed 1, 1200 steps) ===\n"
                  (str/join "\n" (map latency-lines lats))
                  "\nGate 3 (E2 conv full width): median <= 2.000 ms "
                  (if (and med (<= (double med) 2.0)) "PASS" "FAIL")
                  "; p99 <= 5.000 ms "
                  (if (and p99 (<= (double p99) 5.0)) "PASS" "FAIL")
                  (if e2 (format " (median %.3f p99 %.3f ms)" (double med) (double p99)) "")
                  "\n")]
    (io/make-parents (str out-dir "/latency.txt"))
    (spit (str out-dir "/latency.txt") text)
    (spit (str out-dir "/latency.edn") (pr-str lats))
    {:ok gate-ok :median (when e2 (get-in e2 [:e2e :median]))
     :p99 (when e2 (get-in e2 [:e2e :p99])) :results lats}))

(defn- measure-latencies! [out-dir arm-list]
  (write-latency! out-dir (mapv latency-for-arm arm-list)))

;; --- structured bit-identity check -------------------------------------------

(defn- fixture-file [name]
  (let [cands [(io/file "fixtures" name)
               (io/file "demos/doom/fixtures" name)
               (io/file "../../fixtures" name)]
        f (first (filter #(.exists ^java.io.File %) cands))]
    (when-not f (throw (ex-info "fixture not found" {:name name})))
    f))

(defn- read-fixture-states [name]
  (->> (str/split-lines (slurp (fixture-file name)))
       (remove str/blank?)
       (mapv #(json/read-str % :key-fn keyword))))

(defn- plain-item [it]
  {:code (vec (:code it)) :category (:category it)
   :sector (:sector it) :distance (:distance it)
   :salience (:salience it) :novelty (:novelty it)})

(defn- obs-plain [space obs]
  {:items (into {} (for [[k v] (:items obs)] [k (plain-item v)]))
   :scalars (:scalars obs)
   :need-values (:need-values obs)
   :phase (:phase obs)
   :targets (:targets obs)
   :events (vec (sort (:events obs)))
   :feature-vector (vec (agent/feature-vector space obs))})

(defn- structured-check []
  (let [golden (edn/read-string (slurp (fixture-file "structured_observe_golden.edn")))
        space (agent/make-space)
        specs {:basic "basic_states.jsonl"
               :health_gathering "health_states.jsonl"
               :defend_the_center "defend_states.jsonl"}
        matches
        (into {}
              (for [[sid fname] specs]
                (let [cfg (sc/load-scenario sid)
                      got (vec (loop [states (read-fixture-states fname) prev nil acc []]
                                 (if-let [raw (first states)]
                                   (let [obs (classify/observe raw cfg prev)]
                                     (recur (rest states)
                                            (classify/record-observation obs)
                                            (conj acc (obs-plain space obs))))
                                   acc)))]
                  [sid (= (get golden sid) got)])))
        hashes (into {}
                     (for [id [:basic :basic_pixels :basic_pixels_conv
                               :basic_pixels_randproj :basic_pixels_nopool
                               :health_gathering :defend_the_center]]
                       [id (:config-hash (sc/load-scenario id))]))
        expected (merge golden {:hashes hashes})
        ok (and (every? true? (vals matches))
                (= "fnv1a32-5b25066f" (get hashes :basic))
                (= "fnv1a32-e3db6126" (get hashes :health_gathering))
                (= "fnv1a32-42f1f773" (get hashes :defend_the_center))
                (= "fnv1a32-f5a3d495" (get hashes :basic_pixels))
                (= "fnv1a32-84417dce" (get hashes :basic_pixels_conv))
                (= "fnv1a32-9f8b9132" (get hashes :basic_pixels_randproj))
                (= "fnv1a32-a1f87448" (get hashes :basic_pixels_nopool)))]
    {:ok ok :fixture-matches matches :hashes hashes}))

;; --- gates and reporting ----------------------------------------------------

(defn- find-bootstrap [boots a b policy]
  (first (filter #(and (= a (:a %)) (= b (:b %)) (= policy (:policy %))) boots)))

(defn- random-consistency [results]
  (let [by-arm (into {} (map (fn [r] [(:arm r) r]) results))
        proj (fn [arm]
               (let [eps (get-in by-arm [arm :policies :random :summary :per-seed])]
                 (into {}
                       (for [s seeds
                             :let [es (filter #(= s (:seed %)) (:episodes (get-in by-arm [arm :policies :random])))]]
                         [s (mapv (fn [e] [(:seed e) (:episode e) (:reward e)
                                           (:steps e) (:reached? e) (:action-counts e)]) es)]))))
        e1 (proj "E1")]
    (and (every? #(= e1 (proj %)) (filter #(contains? by-arm %) ["E2" "E3" "E4"])))))

(defn- summarize-arm [arm-res]
  (let [slug (:slug arm-res)]
    {:arm (:arm arm-res) :slug slug :label (:label arm-res)
     :encoder (:encoder arm-res) :scenario-id (:scenario-id arm-res)
     :config-hash (:config-hash arm-res)
     :rerun-exact? (:rerun-exact? arm-res)
     :policies
     (into {}
           (for [policy policies
                 :let [p (get-in arm-res [:policies policy])
                       s (:summary p)]]
             [policy
              {:mean-reward (:mean-reward s)
               :sd-reward (:sd-reward s)
               :mean-steps (:mean-steps s)
               :mean-frames (:mean-frames s)
               :reached (:reached s)
               :episodes (:episodes s)
               :threshold (:threshold s)
               :action-totals (:action-totals s)
               :per-seed (:per-seed s)
               :decision-stats (:decision-stats s)
               :rerun-exact? (:rerun-exact? p)}]))}))

(defn- compute-gates [results boots rand-boots latency-summary structured]
  (let [by-arm (into {} (map (fn [r] [(:arm r) r]) results))
        e2-agent (get-in by-arm ["E2" :policies :agent :summary])
        e2-mean (double (:mean-reward e2-agent 1e9))
        e2-reached (long (:reached e2-agent 0))
        b-e1 (find-bootstrap boots "E2" "E1" :agent)
        b-rand (find-bootstrap rand-boots "E2" :random :agent)
        b-e3 (find-bootstrap boots "E2" "E3" :agent)
        gate1-mean (>= e2-mean -100.0)
        gate1-reached (>= e2-reached 27)
        gate1-ci-e1 (and b-e1 (pos? (double (:lo b-e1))))
        gate1-ci-rand (and b-rand (pos? (double (:lo b-rand))))
        gate1 (and gate1-mean gate1-reached gate1-ci-e1 gate1-ci-rand)
        gate2 (and b-e3 (pos? (double (:lo b-e3))))
        width-not-structure (and b-e3 (<= (double (:lo b-e3)) 0.0) (>= (double (:hi b-e3)) 0.0))
        lats (:results latency-summary)
        e2-lat (first (filter #(= "E2" (:arm %)) lats))
        med (get-in e2-lat [:e2e :median])
        p99 (get-in e2-lat [:e2e :p99])
        gate3 (and med p99 (<= (double med) 2.0) (<= (double p99) 5.0))
        gate4 (every? true? (map :rerun-exact? results))
        gate5 (boolean (:ok structured))
        all-gates (and gate1 gate2 gate3 gate4 gate5)]
    {:gate1 {:pass gate1
             :e2-agent-mean e2-mean :mean-threshold -100.0 :mean-pass gate1-mean
             :e2-agent-reached e2-reached :reached-threshold 27 :reached-pass gate1-reached
             :ci-vs-e1 b-e1 :ci-vs-e1-pass gate1-ci-e1
             :ci-vs-random b-rand :ci-vs-random-pass gate1-ci-rand}
     :gate2 {:pass gate2 :ci-vs-e3 b-e3 :e2-beats-e3 (boolean gate2)
             :width-not-structure (boolean width-not-structure)}
     :gate3 {:pass gate3 :median-ms med :p99-ms p99
             :median-threshold 2.0 :p99-threshold 5.0
             :latency latency-summary}
     :gate4 {:pass gate4 :rerun-exact (every? true? (map :rerun-exact? results))}
     :gate5 {:pass gate5 :structured structured}
     :all-gates all-gates
     :adopt-E2? all-gates
     :decision (if all-gates
                 "E2 adopted as D4 encoder"
                 (if width-not-structure
                   "E2 not adopted: width not structure (E2 ~ E3 CI includes 0)"
                   "E2 not adopted; D4 stays on E1 tiles"))}))

(defn- write-summary! [out-dir {:keys [arms-results boots rand-boots gates latency
                                       structured random-ok e4-info]}]
  (let [summaries (mapv summarize-arm arms-results)]
    (io/make-parents (str out-dir "/summary.edn"))
    (spit (str out-dir "/summary.edn")
          (pr-str {:phase 8
                   :method {:seeds seeds :episodes episodes :max-steps max-steps
                            :frame-skip 4 :bootstrap {:reps boot-reps :seed boot-seed
                                                      :clusters "5 seeds; paired seed-mean raw reward differences; percentile 95% CI"}
                            :pre-registration "demos/doom/PREREGISTRATION.md Phase 8"
                            :engine-src-untouched true}
                   :arms summaries
                   :bootstraps boots
                   :random-bootstraps rand-boots
                   :random-encoder-independent random-ok
                   :gates gates
                   :latency latency
                   :structured-check structured
                   :e4 e4-info
                   :latency-txt (str out-dir "/latency.txt")
                   :trials-dir out-dir}))
    summaries))

(defn- report-lines [out-dir summaries boots rand-boots gates latency e4-info random-ok]
  (with-out-str
    (println "=== Phase 8 pixel encoder A/B ===")
    (println "Seeds 1-5 x 12 episodes; basic_pixels family; policies agent, linear-q, random.")
    (println)
    (doseq [s summaries]
      (doseq [policy [:agent :linear-q]
              :let [p (get-in s [:policies policy])]]
        (println (format "%-3s %-24s %-8s mean %8.3f sd %7.2f reached %2d/60 steps %5.1f"
                         (:arm s) (:label s) (name policy)
                         (double (:mean-reward p)) (double (:sd-reward p))
                         (long (:reached p)) (double (:mean-steps p))))))
    (println)
    (println "Reporting amendment stats:")
    (doseq [s summaries
            policy [:agent :linear-q]
            :let [d (get-in s [:policies policy :decision-stats])]]
      (println (format "%-3s %-8s threat-rate %.3f bearing-nonnil %.3f |bearing| mean %.3f median %.3f p10 %.3f p90 %.3f min %.3f max %.3f | items mean %.2f min %d max %d | code-bits mean %.2f min %d max %d"
                       (:arm s) (name policy)
                       (double (:threat-rate d))
                       (double (:bearing-nonnil-fraction d))
                       (double (get-in d [:abs-bearing :mean]))
                       (double (get-in d [:abs-bearing :median]))
                       (double (get-in d [:abs-bearing :p10]))
                       (double (get-in d [:abs-bearing :p90]))
                       (double (get-in d [:abs-bearing :min]))
                       (double (get-in d [:abs-bearing :max]))
                       (double (get-in d [:active-items :mean]))
                       (long (get-in d [:active-items :min]))
                       (long (get-in d [:active-items :max]))
                       (double (get-in d [:active-code-bits :mean]))
                       (long (get-in d [:active-code-bits :min]))
                       (long (get-in d [:active-code-bits :max])))))
    (println)
    (println "Paired-seed bootstrap (10,000 resamples seed 20261217, percentile 95% CI):")
    (doseq [b (concat boots rand-boots)]
      (println (format "%-38s %+8.3f [%+8.3f,%+8.3f] [%s]"
                       (:contrast b) (double (:mean b)) (double (:lo b)) (double (:hi b))
                       (str/join "," (map #(format "%+.2f" (double %)) (:per-seed b))))))
    (println)
    (println "Gates:")
    (println (pr-str (:gate1 gates)))
    (println (pr-str (dissoc (:gate2 gates) :ci-vs-e3)))
    (println (pr-str (dissoc (:gate3 gates) :latency)))
    (println (pr-str (:gate4 gates)))
    (println (pr-str (assoc (:gate5 gates) :structured {:ok (get-in gates [:gate5 :structured :ok])})))
    (println (str "ALL-GATES " (:all-gates gates) " | decision: " (:decision gates)))
    (println (str "E4: " (pr-str e4-info)))
    (println (str "Random encoder-independent: " random-ok))
    (println (str "Latency: E2 median " (get-in latency [:results 1 :e2e :median])
                  " ms p99 " (get-in latency [:results 1 :e2e :p99]) " ms"))
    (println)))

(defn- copy-fixtures! [out-dir]
  (io/make-parents (str out-dir "/fixtures/x"))
  (doseq [f ["pixels_grid_states.jsonl" "structured_observe_golden.edn"]]
    (let [src (fixture-file f)
          dst (io/file (str out-dir "/fixtures/" f))]
      (io/copy src dst))))

(defn- ensure-out! [out-dir]
  (io/make-parents (str out-dir "/summary.edn"))
  (copy-fixtures! out-dir))

(defn run-all
  ([] (run-all default-out))
  ([out-dir]
   (ensure-out! out-dir)
   (let [base-arms (mapv arm-by ["E1" "E2" "E3"])
         _ (println "Running E1/E2/E3 trials (with exact rerun check)...")
         _ (flush)
         arm-results (mapv #(run-arm! out-dir %) base-arms)
         _ (println "Measuring latency E1/E2/E3...")
         _ (flush)
         latency (measure-latencies! out-dir base-arms)
         structured (structured-check)
         boots (all-bootstraps arm-results)
         rand-boots (random-contrasts arm-results)
         random-ok (random-consistency arm-results)
         gates (compute-gates arm-results boots rand-boots latency structured)
         adopt? (:adopt-E2? gates)
         e4-spec (arm-by "E4")
         e4-res (when adopt?
                  (println "E2 passed all gates; running E4 no-pooling ablation...")
                  (flush)
                  (run-arm! out-dir e4-spec))
         all-arms (if e4-res ["E1" "E2" "E3" "E4"] ["E1" "E2" "E3"])
         final-latency (if e4-res
                         (measure-latencies! out-dir (mapv arm-by all-arms))
                         latency)
         arm-results-final (if e4-res (vec (concat arm-results [e4-res])) arm-results)
         final-boots (all-bootstraps arm-results-final)
         final-rand (random-contrasts arm-results-final)
         final-gates (compute-gates arm-results-final final-boots final-rand final-latency structured)
         e4-info (if e4-res
                   {:run? true :reason nil}
                   {:run? false :reason (str "E2 did not pass all gates: " (:decision gates))})
         summaries (write-summary! out-dir
                                   {:arms-results arm-results-final
                                    :boots final-boots :rand-boots final-rand
                                    :gates final-gates :latency final-latency
                                    :structured structured :random-ok random-ok
                                    :e4-info e4-info})
         report (report-lines out-dir summaries final-boots final-rand final-gates
                              final-latency e4-info random-ok)]
     (spit (str out-dir "/report.txt") report)
     (print report)
     (flush)
     {:summary-out (str out-dir "/summary.edn")
      :gates final-gates :e4 e4-info
      :adopt? (:adopt-E2? final-gates)})))

(defn run-latency
  ([] (run-latency default-out))
  ([out-dir]
   (ensure-out! out-dir)
   (measure-latencies! out-dir (mapv arm-by ["E1" "E2" "E3"]))))

(defn -main [& args]
  (let [mode (or (first args) (System/getenv "DOOM_PHASE8_MODE") "all")
        out-dir (or (System/getenv "DOOM_PHASE8_OUT") default-out)]
    (case mode
      "all" (run-all out-dir)
      "latency" (run-latency out-dir)
      (println (str "usage: doom.phase8 [all|latency]\n")))
    (flush)
    (System/exit 0)))
