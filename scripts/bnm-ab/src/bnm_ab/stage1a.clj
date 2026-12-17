(ns bnm-ab.stage1a
  (:require [bnm-ab.metrics :as mt]
            [bnm-ab.world :as w]
            [bnm-ab.adapter :as a]))

(def sims 64)
(def seeds (vec (range 1 13)))
(def burn-in 500)
(def total-bins 700)

(defn- public-result [r]
  (dissoc r :model))

(defn run []
  (mt/self-test)
  (let [full (w/make-structure)
        clean (w/clean-structure)
        flat (w/flat-structure)
        base-obs (w/generate-observations :seed 12345 :bins total-bins)
        cusp-obs (w/generate-observations :seed 12345 :bins total-bins
                                          :shift-bin burn-in
                                          :shift-node "r/leaf3"
                                          :shift-channel 1
                                          :shift-factor 3.0)
        post-mean (get-in cusp-obs [:meta :post-shift-true-mean])
        cases
        [{:label "base-full-holon" :kind :holon :structure full :obs base-obs}
         {:label "base-full-bnm" :kind :bnm :structure full :obs base-obs}
         {:label "base-flat-holon" :kind :holon :structure flat :obs base-obs}
         {:label "base-flat-bnm" :kind :bnm :structure flat :obs base-obs}
         {:label "base-clean-holon" :kind :holon :structure clean :obs base-obs}
         {:label "base-clean-bnm" :kind :bnm :structure clean :obs base-obs}
         {:label "base-full-holon-share-ablation" :kind :holon :structure full :obs base-obs
          :extra-cfg {:share {:mu 0.8 :self-same 0.6 :self-cross 0.01
                              :parent-same 0.05 :parent-cross 0.002
                              :neighbor-same 0.03 :neighbor-cross 0.001}}}
         {:label "changepoint-holon" :kind :holon :structure full :obs cusp-obs
          :track-id "r/leaf3" :track-channel 1 :post-mean post-mean}
         {:label "changepoint-bnm" :kind :bnm :structure full :obs cusp-obs
          :track-id "r/leaf3" :track-channel 1 :post-mean post-mean}
         {:label "changepoint-cusum-holon" :kind :holon :structure full :obs cusp-obs
          :track-id "r/leaf3" :track-channel 1 :post-mean post-mean
          :extra-cfg {:cusum-enabled true}}]
        results (atom [])]
    (doseq [{:keys [label kind structure obs track-id track-channel post-mean extra-cfg]}
            cases]
      (let [t0 (System/nanoTime)
            r (a/run-online {:kind kind
                             :structure structure
                             :bins (:bins obs)
                             :seeds seeds
                             :sims sims
                             :eval-start burn-in
                             :eval-end total-bins
                             :track-id track-id
                             :track-channel track-channel
                             :post-shift-true-mean post-mean
                             :extra-cfg extra-cfg})
            ms (/ (- (System/nanoTime) t0) 1e6)
            model (:model r)
            links (when (or (= label "base-full-holon")
                            (= label "base-full-bnm")
                            (= label "base-full-holon-share-ablation"))
                    (a/summarize-links (a/link-scores kind model structure)))]
        (println "finished" label "in" (Math/round ms) "ms")
        (swap! results conj
               (cond-> (assoc (public-result r)
                              :label label :ms ms :links links)
                 extra-cfg (assoc :extra-cfg extra-cfg)))))
    {:contract {:metrics-self-test (mt/self-test)
                :sims sims :seeds seeds :burn-in burn-in :total-bins total-bins
                :holon-config (a/model-config :holon)
                :bnm-config (a/model-config :bnm)
                :structures {:full (w/structure-summary full)
                             :clean (w/structure-summary clean)
                             :flat (w/structure-summary flat)}
                :obs {:base (:meta base-obs) :changepoint (:meta cusp-obs)}}
     :runs @results}))

(defn -main [& _]
  (let [r (run)]
    (println "===RESULT===")
    (prn r)))
