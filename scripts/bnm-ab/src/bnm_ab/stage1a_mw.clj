(ns bnm-ab.stage1a-mw
  "Multi-world Stage 1a: independent data seeds, nested forecast MC seeds,
  CRPS alongside log score/Brier/coverage/ECE and link recovery."
  (:require [bnm-ab.metrics :as mt]
            [bnm-ab.world :as w]
            [bnm-ab.adapter :as a]
            [clojure.string :as str]))

(def sims 64)
(def mc-seeds [1])
(def burn-in 500)
(def total-bins 700)

(defn env-worlds []
  (if-let [s (System/getenv "BNM_AB_WORLDS")]
    (mapv parse-long (str/split s #","))
    (vec (range 1 13))))

(defn mean [xs] (if (seq xs) (/ (reduce + (map double xs)) (double (count xs))) 0.0))

(defn summarize-run [label kind r structure links?]
  (let [model (:model r)
        links (when links?
                (a/summarize-links (a/link-scores kind model structure)))
        tr (:tracked r)
        t-sum (when tr
                {:id (:id tr) :channel (:channel tr) :n (:n tr)
                 :log-score (:log-score tr)
                 :brier (mean (:brier tr)) :coverage (mean (:coverage tr))
                 :brier-seeds (vec (:brier tr)) :coverage-seeds (vec (:coverage tr))
                 :crps (mean (:crps tr))
                 :recovery-time (:recovery-time tr)
                 :post-shift-true-mean (:post-shift-true-mean tr)})]
    {:label label :kind kind
     :log-score (:log-score r)
     :brier (mean (:brier r)) :coverage (mean (:coverage r)) :crps (mean (:crps r))
     :brier-seeds (vec (:brier r)) :coverage-seeds (vec (:coverage r))
     :crps-seeds (vec (:crps r))
     :ece (get-in r [:reliability :ece])
     :reliability (:reliability r)
     :tracked t-sum
     :links links}))

(defn run-world [full clean flat ws]
  (let [base-obs (w/generate-observations :seed ws :bins total-bins)
        cusp-obs (w/generate-observations :seed ws :bins total-bins
                                          :shift-bin burn-in
                                          :shift-node "r/leaf3"
                                          :shift-channel 1
                                          :shift-factor 3.0)
        post-mean (get-in cusp-obs [:meta :post-shift-true-mean])
        cases
        [[:base-full-holon :holon full base-obs nil false true]
         [:base-full-bnm :bnm full base-obs nil false true]
         [:base-flat-holon :holon flat base-obs nil false false]
         [:base-flat-bnm :bnm flat base-obs nil false false]
         [:base-clean-holon :holon clean base-obs nil false false]
         [:base-clean-bnm :bnm clean base-obs nil false false]
         [:legacy-default-holon :holon full base-obs
          {:share {:mu 0.5 :self-same 0.1 :self-cross 0.01
                   :parent-same 0.2 :parent-cross 0.002
                   :neighbor-same 0.4 :neighbor-cross 0.001}
           :prior-weight 0.02} false true]
         [:changepoint-holon :holon full cusp-obs nil true false]
         [:changepoint-bnm :bnm full cusp-obs nil true false]
         [:changepoint-nocusum-holon :holon full cusp-obs {:cusum-enabled false} true false]]
        runs
        (reduce
         (fn [acc [tag kind structure obs extra tracked? links?]]
           (let [t0 (System/nanoTime)
                 r (a/run-online {:kind kind
                                  :structure structure
                                  :bins (:bins obs)
                                  :seeds mc-seeds
                                  :sims sims
                                  :eval-start burn-in
                                  :eval-end total-bins
                                  :track-id (when tracked? "r/leaf3")
                                  :track-channel (when tracked? 1)
                                  :post-shift-true-mean (when tracked? post-mean)
                                  :extra-cfg extra})
                 ms (Math/round (/ (- (System/nanoTime) t0) 1e6))
                 sr (summarize-run tag kind r structure links?)]
             (println "  world" ws (name tag) "done" ms "ms")
             (assoc acc tag sr)))
         {} cases)]
    {:world-seed ws :runs runs}))

(defn run [world-seeds reference?]
  (mt/self-test)
  (let [full (w/make-structure)
        clean (w/clean-structure)
        flat (w/flat-structure)
        worlds (mapv #(run-world full clean flat %) world-seeds)
        reference (when reference? (run-world full clean flat 12345))]
    {:contract {:metrics-self-test (mt/self-test)
                :sims sims :mc-seeds mc-seeds
                :burn-in burn-in :total-bins total-bins
                :world-seeds (vec world-seeds)
                :reference-world-seed (when reference? 12345)
                :holon-config (a/model-config :holon)
                :bnm-config (a/model-config :bnm)
                :structures {:full (w/structure-summary full)
                             :clean (w/structure-summary clean)
                             :flat (w/structure-summary flat)}}
     :worlds worlds
     :reference reference}))

(defn -main [& _]
  (let [ws (env-worlds)
        ref? (= "1" (System/getenv "BNM_AB_REFERENCE"))
        r (run ws ref?)]
    (println "===RESULT===")
    (prn r)))
