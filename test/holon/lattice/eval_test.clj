(ns holon.lattice.eval-test
  (:require [augur.calibrate :as pcal]
            [augur.math :as m]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [holon.lattice.calibrate :as cal]
            [holon.lattice.eval :as ev]
            [holon.lattice.model :as lat]
            [holon.lattice.track :as tr]))

(def C 6)

(def test-channels [:verbal-coop :material-coop :verbal-conflict :protest :coercion :violence])
(def test-eval-options
  {:channels test-channels
   :escalation-channels [:violence :protest :coercion :verbal-conflict]
   :scored-kinds #{:actor :province :country :subregion}
   :kind-order [:dyad :pair :rest :actor :province :country :subregion :region :world]
   :outcome-exclude-levels #{:region :world}
   :level-names {0 :leaf 1 :local 2 :country 3 :subregion 4 :region 5 :world}
   :levels #{:local :country :subregion :region :world}})

(defn- samples [n & vals]
  (let [per-ch (partition n (concat (mapcat #(repeat n (double %)) vals)
                                    (repeat (* C n) 0.0)))]
    (vec (map (fn [s] (double-array s)) (take C per-ch)))))

(defn- prep [samples-map & {:as opts}]
  (merge {:period 1 :horizon 2 :sims 8
          :ids (vec (keys samples-map))
          :samples samples-map
          :kinds (into {} (map (fn [id] [id :country]) (keys samples-map)))
          :calibration {} :spread {} :spread-mode :coverage
          :channels test-channels
          :eval-options test-eval-options}
         opts))

(defn- hist-entry [& vals]
  (double-array vals))

(deftest spread-learning-formula-matches-bnm-definition
  (let [z90 1.2815515655446004
        row {:level :country :channel :violence :stratum :active
             :q10 1.0 :q50 4.0 :q90 9.0 :actual 12.0}
        sp (cal/learn-spread {} [row])
        s (get sp [:country :violence :active])
        lo (Math/log1p 1.0)
        hi (Math/log1p 9.0)
        sd (/ (- hi lo) (* 2.0 z90)) ; empty spread -> klo=khi=1
        e (- (Math/log1p 12.0) (Math/log1p 4.0))]
    (is (< (Math/abs (- (double (:e2 s)) (* e e))) 1e-12))
    (is (< (Math/abs (- (double (:v s)) (* sd sd))) 1e-12)
        "sd uses the q10/q90 log range and the spread factor sum")
    (is (< (Math/abs (- (double (:n s)) 1.0)) 1e-12))
    (is (< (Math/abs (- (double (:e2-up s)) (* e e))) 1e-12))
    (is (= 0.0 (double (:e2-lo s))))
    ;; non-unit prior spread factors: denominator uses klo + khi, not q10/q90
    (let [spread {[:country :violence :active]
                  {:e2 4.0 :v 1.0 :n 4.0 :e2-up 4.0 :v-up 1.0 :n-up 4.0
                   :e2-lo 0.0 :v-lo 1.0 :n-lo 0.0}}
          {klo :lo khi :hi} (cal/spread-factors spread [:country :violence :active])
          sp2 (cal/learn-spread spread [row])
          s2 (get sp2 [:country :violence :active])
          e2 (- (Math/log1p 12.0) (Math/log1p 4.0))
          ;; decayed klo/khi use spread-factors on the undecayed prior, matching bnm
          sd2 (/ (- (Math/log1p 9.0) (Math/log1p 1.0)) (* z90 (+ (double klo) (double khi))))]
      (is (pos? (double klo)))
      (is (< (Math/abs (- (double (:v s2)) (+ 0.9 (* sd2 sd2)))) 1e-12))
      ;; learn-spread decayed the prior counts by forget 0.9 before adding
      (is (< (Math/abs (- (double (:n s2)) 4.6)) 1e-12))
      (is (< (Math/abs (- (double (:e2 s2)) (+ 3.6 (* e2 e2)))) 1e-12))))
  ;; spread-factor numeric check (clamped, pseudo-count formula)
  (let [sp {[:country :violence :active] {:e2 9.0 :v 4.0 :n 2.0}}]
    (is (< (Math/abs (- (double (cal/spread-factor sp [:country :violence :active]))
                       (Math/sqrt (/ (+ 9.0 (* 10.0 2.0)) (+ 4.0 (* 10.0 2.0))))))
           1e-12))
    (is (= 1.0 (double (cal/spread-factor {} [:country :violence :active]))))
    (is (= 5.0 (double (cal/spread-factor {[:country :violence :active]
                                           {:e2 1000.0 :v 0.0 :n 1.0}}
                                          [:country :violence :active])))
        "clamped at upper spread limit")))

(deftest strata-escalation-and-history-baselines
  (is (ev/escalated? 16.0 10.0 13))
  (is (not (ev/escalated? 1.35 0.9 13)) "needs the floor growth too")
  (is (ev/escalated? 10.5 7.0 13) "ratio met and floor met")
  (is (not (ev/escalated? 1.5 1.0 13)) "floor 0.52 blocks tiny-count noise")
  (is (= :quiet (ev/stratum 0.5 13)))
  (is (= :low (ev/stratum 2.0 13)))
  (is (= :active (ev/stratum 13.0 13)))
  (is (< (Math/abs (- 0.1 (ev/climate-rate {} :country :violence :active))) 1e-12))
  (let [clim (ev/learn-climate {} [{:level :country :channel :violence :stratum :active :escalated true}
                                   {:level :country :channel :violence :stratum :active :escalated false}])]
    (is (< (Math/abs (- (/ 1.1 3.0) (ev/climate-rate clim :country :violence :active))) 1e-12)))
  (is (< (Math/abs (- 0.625 (ev/history-rate [1.0 2.0 4.0] 1 0.25))) 1e-12))
  (let [h (reduce (fn [h p] (ev/add-history h {"a" (double-array [(double p)])} 1))
                  {} (range 8))
        vs (mapv #(aget ^doubles % 0) (get h "a"))]
    (is (= [2.0 3.0 4.0 5.0 6.0 7.0] vs) "history keeps last 6"))
  (let [h (ev/add-history nil {"a" (double-array [1.0])} 1)]
    (is (= 0.0 (aget ^doubles (first (get h "b" [(double-array [0.0])])) 0))
        "missing nodes default to zero when added to history")))

(deftest spread-calibration-preserves-mean-and-learns-coverage
  (let [xs (double-array [1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0])
        mean-of (fn [^doubles a] (/ (reduce + (vec a)) (double (alength a))))
        m0 (mean-of xs)
        w (cal/widen 2.0 xs)]
    (is (< (Math/abs (- (mean-of w) m0)) 1e-9) "widen preserves the mean")
    (is (every? #(>= (aget w %) 0.0) (range (alength w))))
    (is (> (m/quantile w 0.9) (m/quantile xs 0.9)))
    (let [ws (cal/widen-sides {:lo 1.5 :hi 2.5} xs)]
      (is (< (Math/abs (- (mean-of ws) m0)) 1e-9))
      (is (>= (aget ws 7) (aget w 7)))))
  (let [inside (vec (repeat 20 {:level :country :channel :violence :stratum :active
                                :q10 1.0 :q50 2.0 :q90 3.0 :actual 2.0}))
        outside (vec (repeat 20 {:level :country :channel :violence :stratum :active
                                 :q10 1.0 :q50 2.0 :q90 3.0 :actual 10.0}))
        cov-in (cal/learn-coverage {} inside)
        cov-out (cal/learn-coverage {} outside)]
    (is (< (cal/coverage-factor cov-in [:country :violence :active]) 1.0)
        "all inside shrinks the range")
    (is (> (cal/coverage-factor cov-out [:country :violence :active]) 1.0)
        "all outside widens the range")
    (is (> (cal/coverage-factor (cal/learn-by :coverage {} outside) [:country :violence :active]) 1.0))
    (let [side (cal/learn-coverage-sides {} (concat (repeat 15 {:level :country :channel :violence
                                                                :stratum :static :q10 1.0 :q90 3.0 :actual 5.0})
                                                     (repeat 5 {:level :country :channel :violence
                                                                :stratum :static :q10 1.0 :q90 3.0 :actual 0.0})))
          sf (cal/side-factors side [:country :violence :static])]
      (is (> (:hi sf) (:lo sf)) "upper tail widening follows its own excess"))
    (let [sp (cal/learn-spread {} outside)]
      (is (seq sp))
      (is (>= (:e2 (get sp [:country :violence :active])) 0.0))
      (let [xf (cal/spread-factors sp [:country :violence :active])]
        (is (pos? (:hi xf)))
        (is (pos? (:lo xf)))))))

(deftest eval-rows-score-aggregate-and-escalation
  (let [viol (samples 8 2.0 2.0 2.0 2.0 2.0 2.0 2.0 2.0
                      2.0 2.0 2.0 2.0 2.0 2.0 2.0 2.0
                      2.0 2.0 2.0 2.0 2.0 2.0 2.0 2.0
                      2.0 2.0 2.0 2.0 2.0 2.0 2.0 2.0
                      2.0 2.0 2.0 2.0 2.0 2.0 2.0 2.0
                      4.0 4.0 4.0 4.0 4.0 4.0 4.0 4.0)
        fc (prep {"USA" viol})
        ctx {:actual {"USA" (double-array [1.0 1.0 1.0 1.0 1.0 12.0])}
             :hist {"USA" [(hist-entry 1.0 1.0 1.0 1.0 1.0 4.0)]}
             :clim {}}
        r (ev/score fc ctx)
        rows (get-in r [:scored])
        vrow (first (filter #(= :violence (:channel %)) (:rows r)))]
    (is (= 6 (count (:rows r))))
    (is (= 4 (count (:scored r))))
    (is (= 4 (count (:outcomes r))))
    (is (true? (:escalated vrow)) "12 >= 1.5*4 + 2*0.04")
    (is (= :active (:stratum vrow)))
    (is (< (Math/abs (- 0.1 (double (:p-clim vrow)))) 1e-12))
    (is (<= (double (:q10 vrow)) (double (:q50 vrow)) (double (:q90 vrow))))
    (is (<= 0.0 (double (:p-escalate vrow)) 1.0))
    (is (= (double (:p-escalate vrow)) (double (:p-cal vrow)))
        "no calibration table returns raw p")
    (is (map? (get-in r [:totals [:country :violence]])))
    (is (= 1 (:n (get-in r [:totals [:country :violence]]))))
    ;; two-period aggregate and escalation pooling
    (let [r2 (ev/score (assoc fc :period 2) ctx)
          agg (ev/aggregate [r r2])
          esc (ev/escalation-scores (:scored r))]
      (is (= [1 2] (:periods agg)))
      (is (= 1.0 (:n (get-in agg [:totals [:country :violence]]))))
      (is (= 2 (get-in agg [:escalation [:country :violence :all] :n])))
      (is (= 1 (:positives esc)))
      (is (number? (:brier-model esc)))
      (is (number? (:auc-model esc)))
      (is (= 1.0 (get-in esc [:top-model :recall])))
      (is (= 0.25 (get-in esc [:top-model :precision]))))))

(deftest eval-rows-widen-with-learned-period-spread
  (let [smap {"USA" (vec (for [c (range C)]
                               (double-array [1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0])))}
        fc (prep smap)
        ctx {:actual {"USA" (double-array [0.0 0.0 0.0 0.0 0.0 0.0])}
             :hist {"USA" [(hist-entry 1.0 1.0 1.0 1.0 1.0 1.0)]}
             :clim {}}
        r0 (ev/score fc ctx)
        outside (vec (repeat 30 {:level :country :channel :violence :stratum :low
                                 :q10 1.0 :q50 2.0 :q90 3.0 :actual 10.0}))
        spread (cal/learn-by :coverage {} outside)
        r1 (ev/score (assoc fc :spread spread) ctx)
        w0 (get-in (first (filter #(= :violence (:channel %)) (:rows r0))) [:q90])
        w1 (get-in (first (filter #(= :violence (:channel %)) (:rows r1))) [:q90])]
    (is (> (double w1) (double w0)) "learned spread widens the scored range")))

(deftest lookahead-free-forecast-preparation-and-track-register-record
  (let [struct {:nodes [{:id "USA" :level 2 :kind :country}]}
        m0 (lat/create struct {:channels C :period-bins 2})
        g (m/rng 5)
        bins (vec (for [t (range 60)]
                    (let [a (double-array C)]
                      (aset a 5 (double (+ 1 (mod t 5))))
                      a)))
        m (reduce (fn [mm t] (lat/observe! mm t {"USA" (get bins t)})) m0 (range 60))
        fc (lat/forecast m {:horizon 2 :sims 8 :seed 3 :samples? true})
        pf (ev/prepare-forecast m fc {:period 5 :horizon 2 :sims 8 :eval-options test-eval-options})
        ctx {:actual {"USA" (double-array [0 0 0 0 0 8.0])}
             :hist {"USA" [(hist-entry 0 0 0 0 0 4.0)]}
             :clim {}}
        scored (ev/score pf ctx)
        vrow (first (filter #(= :violence (:channel %)) (:rows scored)))]
    (is (= 1 (count (:ids pf))))
    (is (= :country (get-in pf [:kinds "USA"])))
    (is (<= 0.0 (double (:p-escalate vrow)) 1.0))
    (is (<= (double (:q10 vrow)) (double (:q90 vrow))))
    (is (seq (:outcomes scored)))
    ;; live track: register on eve, observe period bins, close on next period
    (let [rows [{:node "USA" :channel :violence :p-escalate 0.4 :sims 8
                 :p-cal 0.35 :p-hist 0.3 :p-clim 0.2 :stratum :active
                 :last 10.0 :low 5.0 :median 10.0 :high 15.0
                 :bin 1 :horizon 2}]
          state0 {:model (assoc (lat/create struct {:channels C :period-bins 2}) :bin 1)
                  :calibration {} :spread {} :spread-mode :coverage
                  :eval-options test-eval-options :track {}}
          mt (tr/register state0 rows)
          _ (is (tr/registered? mt 1))
          _ (is (tr/period-eve? state0))
          _ (is (not (tr/period-eve? mt)))
          obs1 (doto (double-array C) (aset 5 12.0))
          obs2 (doto (double-array C) (aset 5 8.0))
          mt1 (tr/observe mt 2 {"USA" obs1})
          mt2 (tr/observe mt1 3 {"USA" obs2})
          mt3 (tr/observe mt2 4 {"USA" (double-array C)})
          hist (get-in mt3 [:track :hist "USA"])
          rec (tr/record mt3)]
      (is (= 1 (count hist)))
      (is (= 20.0 (aget ^doubles (first hist) 5)))
      (is (empty? (get-in mt3 [:track :forecasts])))
      (is (seq (:calibration mt3)))
      (is (seq (:spread mt3)))
      (let [vrec (get rec [:country :violence])]
        (is (= 1 (get vrec :n)))
        (is (= 1 (get vrec :positives)))
        (is (< (Math/abs (- 0.0 (double (get vrec :cover80)))) 1e-9)
            "actual above high")
        (is (< (Math/abs (- 0.36 (double (get vrec :brier-model)))) 1e-9)))
      (let [part (tr/->part (:track mt3))
            back (tr/<-part part)]
        (is (= (mapv vec hist) (mapv vec (get-in back [:hist "USA"]))))
        (is (every? #(instance? (Class/forName "[D") %) (get-in back [:hist "USA"]))))
      ;; outlook produces scorable rows and registers at an eve
      (let [mo {:model (assoc m :bin 61)
                :calibration {} :spread {} :spread-mode :coverage
                :eval-options test-eval-options
                :track {:hist {"USA" [(hist-entry 0 0 0 0 0 4.0)]}}}
            out (tr/outlook mo {:horizon 2 :sims 8 :seed 2 :min-rate 0.0})
            vout (first (filter #(= :violence (:channel %)) out))]
        (is (= 6 (count out)))
        (is (<= 0.0 (double (:p-escalate vout)) 1.0))
        (is (<= (double (:low vout)) (double (:median vout)) (double (:high vout))))))))

(deftest generic-eval-defaults-options-and-track-derivation
  (testing "generic channel names, escalation channels, kinds, order and thresholds"
    (let [struct {:nodes [{:id "n" :level 0 :kind :sensor}]}
          m (lat/create struct {:channels 2})
          fc (lat/forecast m {:horizon 2 :sims 4 :seed 1 :samples? true})
          opts {:eval-options {:channels [:a :b]
                               :escalation-channels [:b]
                               :scored-kinds #{:sensor}
                               :kind-order [:sensor]
                               :top-k 1
                               :history-length 2
                               :escalation-ratio 2.0
                               :escalation-floor 0.5
                               :quiet-rate 0.2 :active-rate 2.0}}
          pf (ev/prepare-forecast m fc (merge {:period 1 :horizon 2 :sims 4} opts))
          ctx {:actual {"n" (double-array [1.0 3.0])}
               :hist {"n" [(double-array [1.0 1.0])]}
               :clim {}}
          r (ev/score pf ctx)]
      (is (= [:a :b] (:channels pf)))
      (is (= ["n"] (:ids pf)))
      (is (= 1 (count (:scored r))) "only escalation channel :b")
      (is (= [:b] (distinct (map :channel (:scored r)))))
      (is (= :b (first (map (comp first :key) (:outcomes r)))))
      (is (true? (ev/escalated? 2.0 0.9 2 {:escalation-ratio 2.0 :escalation-floor 0.5})))
      (is (not (ev/escalated? 1.3 0.9 2)))
      (is (= :quiet (ev/stratum 0.38 2 {:quiet-rate 0.2})))
      (is (= :low (ev/stratum 2.0 2 {:quiet-rate 0.2 :active-rate 2.0})))
      (is (pos? (count (keys (get (ev/aggregate [r]) :escalation)))))
      (let [h (reduce (fn [h p]
                        (ev/add-history h {"a" (double-array [(double p)])} 1
                                        {:history-length 2}))
                      {} (range 5))
            got (get h "a")]
        (is (= 2 (count got)))
        (is (= [3.0 4.0] (mapv #(aget ^doubles % 0) got))))
      (is (= 1.0 (get-in (ev/escalation-scores (:scored r) {:top-k 1})
                         [:top-model :recall])))))
    (testing "channel names default to generated :chN names when config has none"
      (let [m (lat/create {:nodes [{:id "n" :level 0}]} {:channels 2})
            fc (lat/forecast m {:horizon 1 :sims 2 :seed 1 :samples? true})
            pf (ev/prepare-forecast m fc {:period 1 :horizon 1 :sims 2})]
        (is (= [:ch0 :ch1] (:channels pf)))))
  (testing "track derives level names/levels from model nodes and channel names from config"
    (let [m (lat/create {:nodes [{:id "p" :level 1 :kind :aggregate :children ["c"]}
                                 {:id "c" :level 0 :kind :leaf}]}
                        {:channels 2 :channel-names [:a :b] :period-bins 2})
          state {:model (assoc m :bin 1)
                 :calibration {} :spread {} :spread-mode :coverage
                 :track {:hist {"c" [(double-array [1.0 1.0])]}}}
          out (tr/outlook state {:horizon 2 :sims 4 :seed 1 :min-rate 0.0})]
      (is (seq out))
      (is (every? #{:a :b} (map :channel out)))
      (is (every? #(= :aggregate (:level %)) out))
      (is (every? #(= "p" (:node %)) out)))))

(deftest aggregate-filtered-shape-and-read-scored-keyword-string
  (let [dir (java.io.File/createTempFile "holon-eval-test" "")
        _ (.delete dir)
        _ (.mkdirs dir)
        path (str (java.io.File. dir "scored.edn"))
        kw-rows [{:period 1 :level :country :channel :violence :stratum :active
                  :p-escalate 0.4 :p-cal 0.4 :p-hist 0.3 :p-clim 0.2
                  :sims 8 :escalated true}
                 {:period 1 :level :country :channel :protest :stratum :low
                  :p-escalate 0.2 :p-cal 0.2 :p-hist 0.1 :p-clim 0.1
                  :sims 8 :escalated false}]
        str-rows [{:period 1 :level "country" :channel "violence" :stratum :active
                   :p-escalate 0.4 :p-cal 0.4 :p-hist 0.3 :p-clim 0.2
                   :sims 8 :escalated true}]
        opts {:scored-kinds #{:country "country"}
              :escalation-channels [:violence :protest "violence"]
              :kind-order [:country "country"]}]
    (try
      (with-open [w (ev/open-scored path)]
        (ev/write-scored! w (concat kw-rows str-rows)))
      (testing "read-scored prefilter handles string and keyword filters"
        (is (= 1 (count (ev/read-scored path :country :violence))))
        (is (= 1 (count (ev/read-scored path "country" "violence"))))
        (is (= "country" (:level (first (ev/read-scored path "country" nil)))))
        (is (= :country (:level (first (ev/read-scored path :country nil))))))
      (testing "2/3-arity aggregate uses flat readable keys like 1-arity"
        (let [results [{:period 1 :totals {}}]
              agg1 (ev/aggregate results)
              agg3 (ev/aggregate results path opts)
              esc3 (:escalation agg3)]
          (is (every? vector? (keys (:escalation agg1))))
          (is (every? vector? (keys esc3)))
          (is (contains? esc3 [:country :violence :all]))
          (is (contains? esc3 ["country" "violence" :all]))
          (is (= 1 (get-in esc3 [[:country :violence :all] :n])))
          (is (= 1 (get-in esc3 [["country" "violence" :all] :n])))
          (is (= esc3 (edn/read-string (pr-str esc3)))
              "aggregate escalation map is readable EDN")
          (is (not (str/includes? (pr-str esc3) "::")))))
      (finally
        (.delete (io/file path))
        (.delete dir)))))

(deftest outlook-forwards-learned-track-shock-spread-to-posterior-nb
  (let [struct {:nodes [{:id "A" :kind :country :level 0}]}
        m0 (lat/create struct {:channels 1 :period-bins 2
                               :shock {:sd 0.0 :volume 20.0 :learn true}})
        m (reduce (fn [mm t]
                    (lat/observe! mm t {"A" (double-array [2.0])}))
                  m0 (range 4))
        state0 {:model m :calibration {} :spread {} :spread-mode :coverage
                :track {}}
        rows (tr/outlook state0 {:horizon 2 :sims 64 :seed 1 :min-rate 0.0})
        registered (tr/register state0 rows)
        ;; period 2 covers bins 4 and 5; both actuals are far above the range
        s1 (tr/observe registered 4 {"A" (double-array [20.0])})
        s2 (tr/observe s1 5 {"A" (double-array [20.0])})
        closed (tr/observe s2 6 {"A" (double-array [2.0])})
        learned-spread (:spread closed)
        shock-sd (get-in learned-spread [[:shock :country :ch0] :sd])
        out-learned (tr/outlook closed {:horizon 2 :sims 128 :seed 3 :min-rate 0.0})
        out-reverted (tr/outlook (assoc closed :spread {})
                                 {:horizon 2 :sims 128 :seed 3 :min-rate 0.0})
        row-l (first (filter (fn [r] (= :ch0 (:channel r))) out-learned))
        row-r (first (filter (fn [r] (= :ch0 (:channel r))) out-reverted))]
    (is (some? shock-sd))
    (is (pos? (double shock-sd)) "track close learns a positive shock scale")
    (is (seq out-learned))
    (is (not= [(double (:expected row-l)) (double (:high row-l))]
              [(double (:expected row-r)) (double (:high row-r))])
        "outlook feeds the state's learned shock spread into posterior-nb")
    (is (>= (- (double (:high row-l)) (double (:low row-l)))
            (- (double (:high row-r)) (double (:low row-r)))))))
