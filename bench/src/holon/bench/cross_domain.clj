(ns holon.bench.cross-domain
  "Adapter-only code dependency graph and market-stream generality fixtures."
  (:require [holon.agent.episodic :as episodic]
            [holon.agent.episodic-retrieval :as retrieval]
            [holon.agent.working-context :as context]
            [holon.spatial :as spatial]
            [holon.store :as store]))

(def cells (spatial/all-cells 1))
(def cell-a (nth cells 0))
(def cell-b (nth cells 1))

(defn- frame [cell regime]
  {:level 2 :cell-id cell :cell-p1 cell :cell-p2 cell
   :layout-epoch 0 :regime-epoch regime :sojourn-scale 2.0})

(defn- event-row [id cell regime state action outcome tick payload]
  {:ep-id id :level 2 :cell-id cell :cell-p1 cell :cell-p2 cell
   :layout-epoch 0 :regime-epoch regime :episode-number 0
   :start-tick tick :end-tick (inc tick) :time-bucket tick
   :state-id state :action-or-option action :outcome outcome
   :need-deltas {} :duration 1.0 :reward 0.0 :damage 0.0
   :surprise 0.0 :salience 2.0 :cue-sdr [0] :payload payload})

(defn- append-domain-history! [store-impl cell regime state action outcome payload]
  (store/append-episodes!
   store-impl
   (for [i (range 32)]
     (event-row (str "event-" cell "-" regime "-" i) cell regime
                state action outcome i payload))))

(defn- request [tick cell regime]
  {:tick tick :frame (frame cell regime) :goal-frames []
   :cue-bits [0] :hot-evidence 0 :regime-epoch regime})

(defn- outcome-log-loss [result state action outcome]
  (let [overlay (context/rebuild-overlay (:entries result))
        counts (get-in overlay [:overlays :outcomes [state action]] {})
        total (reduce + 0.0 (vals counts))
        p (if (pos? total) (/ (double (get counts outcome 0.0)) total) 0.5)]
    (- (Math/log (max 1.0e-12 p)))))

(defn- dependency-layout [graph roots]
  (let [depths (loop [frontier (set roots) depth 0 seen {}]
                 (if (empty? frontier)
                   seen
                   (let [seen (reduce #(assoc %1 %2 depth) seen frontier)
                         next (set (mapcat #(get graph % []) frontier))]
                     (recur (set (remove seen next)) (inc depth) seen))))
        nodes (sort-by #(get depths %) (keys depths))]
    {:cells (mapv #(nth cells (get depths %)) nodes)
     :node-cells (into {} (map (fn [node] [node (nth cells (get depths node))]) nodes))
     :propagated-events (dec (count nodes))}))

(defn- code-gate []
  (let [graph {:core [:parser] :parser [:analyzer] :analyzer [:codegen]}
        layout (dependency-layout graph [:core])
        inner (episodic/memory-episodic-store)
        block (spatial/where-block-by (:node-cells layout) (keys (:node-cells layout)))]
    (append-domain-history! inner cell-a 1 :analyzer :propagate 1
                            {:event :fault :next-state-id :codegen})
    (append-domain-history! inner cell-b 1 :analyzer :propagate 0
                            {:event :edit :next-state-id :parser})
    (let [result (retrieval/retrieve-context inner {} (request 40 cell-a 1))
          wrong (retrieval/retrieve-context inner {} (request 40 cell-b 1))]
      (assoc layout
             :where-block block
             :log-loss (outcome-log-loss result :analyzer :propagate 1)
             :global-log-loss (Math/log 2.0)
             :wrong-subsystem-log-loss (outcome-log-loss wrong :analyzer :propagate 1)
             :scanned (get-in result [:counters :scanned])
             :loaded (get-in result [:counters :loaded])))))

(defn- market-gate []
  (let [inner (episodic/memory-episodic-store)]
    (append-domain-history! inner cell-a 1 :risk-on :rebalance 1
                            {:price 104.0 :volume 1.4 :regime :bull})
    (append-domain-history! inner cell-b 1 :risk-on :rebalance 0
                            {:price 96.0 :volume 2.1 :regime :bear})
    (let [result (retrieval/retrieve-context inner {} (request 50 cell-a 1))
          wrong (retrieval/retrieve-context inner {} (request 50 cell-b 1))]
      {:log-loss (outcome-log-loss result :risk-on :rebalance 1)
       :global-log-loss (Math/log 2.0)
       :wrong-regime-log-loss (outcome-log-loss wrong :risk-on :rebalance 1)
       :scanned (get-in result [:counters :scanned])
       :loaded (get-in result [:counters :loaded])})))

(defn run-all []
  (let [code (code-gate)
        market (market-gate)]
    {:schema-version 1 :benchmark :cross-domain
     :code code :market market
     :checks {:code-dependency-geometry
              (and (= 3 (:propagated-events code))
                   (seq (:where-block code))
                   (< (:log-loss code) (:global-log-loss code))
                   (< (:log-loss code) (:wrong-subsystem-log-loss code))
                   (<= (:scanned code) 256))
              :market-regime-retrieval
              (and (< (:log-loss market) (:global-log-loss market))
                   (< (:log-loss market) (:wrong-regime-log-loss market))
                   (<= (:scanned market) 256))}}))

(defn -main [& _]
  (prn (run-all)))
