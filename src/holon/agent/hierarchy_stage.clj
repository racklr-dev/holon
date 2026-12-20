(ns holon.agent.hierarchy-stage
  "Event-driven hierarchy stage: bounded event clock, boundary crossing
  detection, sojourn aggregation, top-down selection/projection, semi-Markov
  option updates, interrupts, hindsight relabeling and slow consolidation."
  (:require [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy-consolidation :as consolidation]
            [holon.agent.hierarchy-goals :as goals]
            [holon.agent.hierarchy-interrupts :as interrupts]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.hierarchy-validation :as hv]
            [holon.agent.metastable :as metastable]))

(set! *unchecked-math* true)

(defn- add-accum [acc data]
  {:reward (+ (double (:reward acc 0.0))
              (double (or (:reward data) 0.0)))
   :need-deltas (merge-with + (:need-deltas acc {})
                            (or (:need-deltas data) {}))
   :events (vec (take-last 64 (concat (:events acc [])
                                     (or (:events data) []))))
   :damage (+ (double (:damage acc 0.0))
              (double (or (:damage data) 0.0)))})

(defn- accum-step [level step-data]
  (assoc-in level [:current :accum]
            (add-accum (get-in level [:current :accum]
                               (levels/empty-accum))
                       step-data)))

(defn- accum-summary [level summary]
  (assoc-in level [:current :accum]
            (add-accum (get-in level [:current :accum]
                               (levels/empty-accum))
                       summary)))

(defn- encode-outcome [level accum]
  (let [schema (:outcome-schema level)]
    (if (and schema (seq (:entries schema)))
      (grounding/encode-outcome schema (:need-deltas accum {})
                                (set (:events accum [])))
      0)))

(defn- termination-event [cur spec]
  {:tick (long (:tick spec)) :level (long (:level-index spec))
   :kind :option-terminated :cause :boundary-crossing
   :from-basin (:prev-basin spec) :to-basin (:next-basin spec)
   :from-micro (:prev-micro spec) :to-micro (:next-micro spec)
   :option (:oid spec) :target (:target spec) :option-kind (:kind spec)
   :duration (:tau spec) :outcome (:outcome spec)
   :reward (double (get-in cur [:accum :reward] 0.0))
   :need-deltas (get-in cur [:accum :need-deltas] {})})

(defn- add-relabel-adjacency [level spec res]
  (if (:relabel? res)
    (let [a (:prev-basin spec)
          b (:next-basin spec)]
      (update-in level [:basin-map :adjacency]
                 (fn [adj]
                   (-> adj
                       (update a (fnil conj #{}) b)
                       (update b (fnil conj #{}) a)))))
    level))

(defn- termination-level [level spec res]
  (let [model (:model res)]
    (-> level
        (assoc :semimarkov model
               :options (planner/option-records model))
        (update-in [:stats :boundary-crossings] (fnil inc 0))
        (update-in [:stats :ticks] (fnil inc 0))
        (cond-> (:relabel? res)
          (update-in [:stats :relabels] (fnil inc 0)))
        (add-relabel-adjacency spec res))))

(defn- termination-update [level spec cur]
  (let [oid (:option cur)
        tick (long (:tick spec))
        start (long (:sojourn-start-tick cur 0))
        tau (max 1 (- tick start))
        outcome (encode-outcome level (:accum cur))
        damage (interrupts/interrupt-damage cur)
        tspec (assoc spec :oid oid :tau tau :outcome outcome
                     :target (:target cur) :kind (:kind cur)
                     :damage damage)
        res (interrupts/apply-boundary-model level tspec)
        ev (assoc (termination-event cur tspec)
                  :failure? (boolean (:failure? res))
                  :damage (:damage res)
                  :relabel? (boolean (:relabel? res))
                  :relabel-option (:relabel-option res))]
    {:level (termination-level level tspec res)
     :event ev
     :relabel? (:relabel? res)}))

(declare select-for-level bubble-level fresh-chain set-fresh-current select-fresh-levels)

(defn- terminate-option [coord spec]
  (let [idx (:level-index spec)
        level (get-in coord [:levels idx])
        cur (:current level)
        out (termination-update level (assoc spec :cfg (:config coord)) cur)
        tick (long (:tick spec))]
    (-> coord
        (assoc-in [:levels idx] (:level out))
        (levels/bump-stat :boundary-crossings 1)
        (cond-> (:relabel? out) (levels/bump-stat :relabels 1))
        (levels/record-event (:event out))
        (levels/set-current-basin {:level-index idx :basin (:next-basin spec)
                                   :micro (:next-micro spec) :tick tick}))))

(defn- selected-level [level sel cfg]
  (let [margin (double (:margin sel))
        visits (inc (long (get-in level [:confidence :visits] 0)))
        conf (planner/confidence-factor margin visits cfg)]
    (-> level
        (assoc-in [:confidence :efe-margin] margin)
        (assoc-in [:confidence :planning-uncertainty]
                  (double (:uncertainty sel)))
        (assoc-in [:confidence :visits] visits)
        (assoc-in [:confidence :efe-confidence] conf)
        (assoc-in [:cache :efe] (:efe sel))
        (assoc-in [:current :option] (:option sel))
        (assoc-in [:current :target] (:target sel))
        (assoc-in [:current :kind] (:kind sel))
        (update-in [:stats :ticks] (fnil inc 0)))))

(defn- parent-context [coord level-index level]
  (let [parent (get-in coord [:levels (inc (long level-index))])
        td (get-in parent [:cache :top-down])]
    (when (and td (seq (:V td)))
      {:td td :idx (planner/basin-index-map level)})))

(defn- merge-parent-opts [ctx coord level-index level]
  (if-let [p (parent-context coord level-index level)]
    (let [po (planner/project-for-level
              (:td p)
              {:cfg (:config coord) :drive-features (:drive-features ctx)
               :uncertainty (:uncertainty ctx)
               :state-index-fn (fn [b] (get (:idx p) b))})]
      (if po (merge ctx po) ctx))
    ctx))

(defn- selection-event [m]
  {:tick (long (:tick m)) :level (long (:level-index m))
   :kind :option-selected :cause :replan :basin (:basin m)
   :option (get-in m [:sel :option]) :target (get-in m [:sel :target])
   :option-kind (get-in m [:sel :kind])
   :margin (get-in m [:sel :margin])
   :risk-penalty (double (or (get-in m [:sel :risk-penalty]) 0.0))
   :confidence (get-in m [:level1 :confidence :efe-confidence])})

(defn- selection-coord [coord level-index basin m]
  (let [{:keys [level1 td sel gids bits]} m
        c1 (-> coord
                (assoc-in [:levels level-index] level1)
                (assoc-in [:levels level-index :cache :top-down] td)
                (assoc :goal-ids gids)
                (assoc-in [:goal-sdrs (long level-index)] bits)
                (assoc :active (levels/selection-active
                                (assoc-in coord [:levels level-index] level1)
                                level-index basin sel))
                (levels/bump-stat :top-down-applied 1))]
    (if (= 1 (long level-index))
      (assoc c1 :top-down td)
      c1)))

(defn- commit-selection [coord level-index basin {:keys [level1 sel ctx tick]}]
  (let [td (planner/project-top-down level1 (:config coord)
                                     (assoc ctx :tick tick))
        [gids bits] (goals/ensure-goal-sdr (:goal-ids coord) (:option sel))
        coord1 (selection-coord coord level-index basin
                                {:level1 level1 :td td :sel sel
                                 :gids gids :bits bits})]
    (levels/record-event
     coord1 (selection-event
             {:level-index level-index :basin basin
              :sel sel :level1 level1 :tick tick}))))

(defn- select-for-level [coord {:keys [level-index ctx]}]
  (let [level (get-in coord [:levels level-index])
        basin (get-in level [:current :basin])]
    (if (nil? basin)
      coord
      (let [sctx (merge-parent-opts ctx coord level-index level)
            sel (planner/select-option level sctx (:config coord))
            tick (long (or (:tick sctx)
                           (get-in coord [:clock :tick] 0)))
            level1 (selected-level level sel (:config coord))]
        (commit-selection coord level-index basin
                          {:level1 level1 :sel sel :ctx sctx :tick tick})))))

(defn- within-basin-step [coord {:keys [level-index micro tick]}]
  (let [cur (get-in coord [:levels level-index :current])
        start (long (:sojourn-start-tick cur 0))
        soj (max (long (:sojourn cur 0)) (- (long tick) start))]
    (-> coord
        (assoc-in [:levels level-index :current :micro] micro)
        (assoc-in [:levels level-index :current :last-micro] micro)
        (assoc-in [:levels level-index :current :sojourn] soj))))

(defn- within-level-at-event [level summary next tick]
  (let [l1 (if (some? summary) (accum-summary level summary) level)
        cur (:current l1)
        start (long (:sojourn-start-tick cur 0))
        soj (max (long (:sojourn cur 0)) (- (long tick) start))]
    (-> l1
        (assoc-in [:current :micro] next)
        (assoc-in [:current :last-micro] next)
        (assoc-in [:current :sojourn] soj))))

(defn- init-basin-and-select [coord {:keys [level-index basin micro tick ctx]}]
  (-> coord
      (levels/set-current-basin {:level-index level-index :basin basin
                                 :micro micro :tick tick})
      (select-for-level {:level-index level-index :ctx ctx})))

(defn- bubble-boundary [coord tr cur nxt]
  (let [idx (:level-index tr)
        level (get-in coord [:levels idx])
        summary (:summary tr)
        lvl1 (if (some? summary) (accum-summary level summary) level)
        old-acc (get-in lvl1 [:current :accum])
        ctx (:ctx tr)
        tick (long (:tick ctx))
        coord1 (-> coord
                   (assoc-in [:levels idx] lvl1)
                   (terminate-option
                    {:level-index idx :prev-micro (:prev tr)
                     :next-micro (:next tr) :prev-basin cur
                     :next-basin nxt :tick tick :ctx ctx}))]
    (-> (bubble-level coord1 {:level-index (inc (long idx)) :prev cur
                              :next nxt :summary old-acc :ctx ctx})
        (select-for-level {:level-index idx :ctx ctx}))))

(defn- bubble-level [coord {:keys [level-index prev next summary ctx]}]
  (if (>= (long level-index) (count (:levels coord)))
    coord
    (let [level (get-in coord [:levels level-index])
          cur (get-in level [:current :basin])
          nxt (levels/mapped-basin level next)
          tick (long (:tick ctx))]
      (cond
        (and (nil? cur) (nil? nxt)) coord
        (nil? cur) (init-basin-and-select
                    coord {:level-index level-index :basin nxt :micro next
                           :tick tick :ctx ctx})
        (or (nil? nxt) (= cur nxt))
        (assoc-in coord [:levels level-index]
                  (within-level-at-event level summary next tick))
        :else (bubble-boundary coord
                               {:level-index level-index :prev prev
                                :next next :summary summary :ctx ctx}
                               cur nxt)))))

(defn- level1-boundary [coord {:keys [prev next cur nxt ctx]}]
  (let [level (get-in coord [:levels 1])
        old-acc (get-in level [:current :accum])
        tick (long (:tick ctx))
        coord1 (terminate-option
                coord {:level-index 1 :prev-micro prev :next-micro next
                       :prev-basin cur :next-basin nxt
                       :tick tick :ctx ctx})]
    (-> (bubble-level coord1 {:level-index 2 :prev cur :next nxt
                              :summary old-acc :ctx ctx})
        (select-for-level {:level-index 1 :ctx ctx}))))

(defn- init-chain [coord {:keys [level-index basin micro]}]
  (loop [lvl (long level-index) m micro b basin acc []]
    (if (or (>= lvl (count (:levels coord))) (nil? b))
      acc
      (let [level (get-in coord [:levels lvl])
            cur-basin (get-in level [:current :basin])]
        (if (some? cur-basin)
          acc
          (let [next-b (when (< (inc lvl) (count (:levels coord)))
                         (levels/mapped-basin
                          (get-in coord [:levels (inc lvl)]) b))]
            (recur (inc lvl) b next-b
                   (conj acc {:level-index lvl :basin b :micro m}))))))))

(defn- init-level-chain [coord {:keys [level-index basin micro tick ctx]}]
  (let [chain (init-chain coord {:level-index level-index
                                 :basin basin :micro micro})]
    (if (empty? chain)
      coord
      (-> coord
          (set-fresh-current chain tick)
          (select-fresh-levels chain ctx)))))

(defn- advance-level1 [coord {:keys [prev next ctx]}]
  (let [level (get-in coord [:levels 1])
        cur (get-in level [:current :basin])
        nxt (levels/mapped-basin level next)
        tick (long (:tick ctx))]
    (cond
      (and (nil? cur) (nil? nxt)) coord
      (nil? cur) (init-level-chain
                  coord {:level-index 1 :basin nxt :micro next
                         :tick tick :ctx ctx})
      (or (nil? nxt) (= cur nxt))
      (within-basin-step coord {:level-index 1
                                :micro (or next (:micro (:current level)))
                                :tick tick})
      :else (level1-boundary coord {:prev prev :next next
                                    :cur cur :nxt nxt :ctx ctx}))))

(defn- process-level1 [coord step-data]
  (if (< (count (:levels coord)) 2)
    coord
    (let [level (get-in coord [:levels 1])
          cur-basin (get-in level [:current :basin])
          coord0 (if cur-basin
                   (assoc-in coord [:levels 1] (accum-step level step-data))
                   coord)]
      (advance-level1 coord0
                      {:prev (:prev-state-id step-data)
                       :next (:next-state-id step-data)
                       :ctx step-data}))))

(defn- interrupt-event [cur spec cause]
  (let [{:keys [level-index basin micro tick duration outcome damage
                elapsed upper]} spec]
    {:tick (long tick) :level (long level-index)
     :kind :option-interrupted :cause cause
     :from-basin basin :to-basin basin
     :from-micro micro :to-micro micro
     :option (:option cur) :target (:target cur)
     :option-kind (:kind cur)
     :duration (long duration) :outcome outcome
     :damage (double damage)
     :reward (double (get-in cur [:accum :reward] 0.0))
     :elapsed (long (or elapsed duration))
     :upper (when upper (long upper))}))

(defn- interrupt-level-state [level {:keys [basin oid outcome tau damage]}]
  (let [model (interrupts/apply-interrupt-model
               level {:basin basin :oid oid :outcome outcome
                      :tau tau :damage damage})]
    (-> level
        (assoc :semimarkov model
               :options (planner/option-records model))
        (update-in [:stats :interrupts] (fnil inc 0))
        (update-in [:stats :ticks] (fnil inc 0)))))

(defn- interrupt-spec [msg cur facts]
  (assoc msg :level-index (:level-index facts) :basin (:basin facts)
         :micro (:micro cur) :tick (:tick facts)
         :duration (:tau facts) :outcome (:outcome facts)
         :damage (:damage facts)))

(defn- interrupt-facts [coord level-index level ctx]
  (let [cur (:current level)
        tick (long (:tick ctx))]
    {:level-index level-index :basin (:basin cur) :tick tick
     :tau (max 1 (- tick (long (:sojourn-start-tick cur 0))))
     :outcome (encode-outcome level (:accum cur))
     :damage (interrupts/interrupt-damage cur)}))

(defn- finish-interrupt [coord {:keys [level-index level1 cur facts msg]}]
  (let [tick (long (:tick facts))]
    (-> coord
        (assoc-in [:levels level-index] level1)
        (levels/bump-stat :interrupts 1)
        (levels/record-event
         (interrupt-event cur (interrupt-spec msg cur facts) (:cause msg)))
        (levels/set-current-basin {:level-index level-index
                                   :basin (:basin facts)
                                   :micro (:micro cur) :tick tick}))))

(defn- interrupt-cause [coord level-index tick]
  (if (interrupts/shock-this-tick? coord tick)
    {:cause :shock}
    (when-let [info (interrupts/timeout-info coord level-index tick)]
      {:cause :timeout :elapsed (:elapsed info) :upper (:upper info)})))

(defn- interrupt-one [coord idx ctx]
  (let [level (get-in coord [:levels idx])
        cur (:current level)
        basin (:basin cur)
        oid (:option cur)
        tick (long (:tick ctx))]
    (when (and basin oid)
      (when-let [msg (interrupt-cause coord idx tick)]
        (let [facts (interrupt-facts coord idx level ctx)
              level1 (interrupt-level-state level (assoc facts :oid oid))
              msg' (assoc msg :level-index idx :ctx ctx)]
          {:coord (finish-interrupt coord {:level-index idx :level1 level1
                                           :cur cur :facts facts :msg msg'})
           :level-index idx})))))

(defn- check-interrupts [coord ctx]
  (let [[coord1 affected]
        (reduce (fn [[c acc] idx]
                  (if-let [r (interrupt-one c idx ctx)]
                    [(:coord r) (conj acc (:level-index r))]
                    [c acc]))
                [coord []] (range 1 (count (:levels coord))))]
    (reduce (fn [c idx]
              (select-for-level c {:level-index idx :ctx ctx}))
            coord1 (reverse affected))))

(defn- add-level1 [coord part]
  (let [lvl (levels/make-relational-level
             1 (:partition part)
             {:config (:config coord)
              :outcome-schema (get-in coord [:levels 0 :outcome-schema])
              :registry (:registry part)})]
    (-> coord
        (assoc :levels (conj (:levels coord) lvl))
        (update-in [:stats :dormant-ticks] assoc 1 0)
        (levels/bump-stat :spawns 1)
        (levels/record-event {:tick (long (get-in coord [:clock :tick] 0))
                              :level 1 :kind :level-spawned
                              :cause :partition}))))

(defn- sync-level-from-partition [coord part]
  (let [levels (:levels coord)
        p (:partition part)]
    (cond
      (not= :partition (:status p)) coord
      (<= (count levels) 1) (add-level1 coord part)
      :else (consolidation/sync-level1-partition coord part))))

(defn- update-partitioner [coord prev next]
  (let [part0 (get-in coord [:consolidation :partitioner])
        part (if (and prev next)
               (metastable/observe-transition part0 prev next)
               part0)]
    (-> coord
        (assoc-in [:consolidation :partitioner] part)
        (assoc-in [:consolidation :last-result] (:last-result part))
        (assoc-in [:consolidation :registry] (:registry part)))))

(defn- update-level0 [coord step-data]
  (let [micro (:next-state-id step-data)
        reg (when-let [g (:grounding step-data)]
              (or (:registry g) g))
        l0 (get-in coord [:levels 0])]
    (-> coord
        (assoc-in [:levels 0 :registry] (or reg (:registry l0)))
        (assoc-in [:levels 0 :current :micro] micro)
        (assoc-in [:levels 0 :current :last-micro] micro)
        (update-in [:levels 0 :stats :ticks] (fnil inc 0)))))

(defn- level-active-at? [coord idx tick]
  (boolean (some (fn [ev]
                   (and (= (long tick) (long (:tick ev)))
                        (= (long idx) (long (:level ev)))))
                 (:events coord))))

(defn- bump-dormant-one [coord idx tick]
  (if (level-active-at? coord idx tick)
    coord
    (update-in coord [:stats :dormant-ticks] update idx (fnil inc 0))))

(defn- bump-dormant-ticks [coord tick]
  (reduce (fn [c idx] (bump-dormant-one c idx tick))
          coord (range 1 (count (:levels coord)))))

(defn- refresh-top-down-level [coord idx step-data]
  (let [td (get-in coord [:levels idx :cache :top-down])]
    (if td
      (let [td1 (planner/refresh-top-down td (:config coord)
                                          (:drive-features step-data)
                                          (:uncertainty step-data))]
        (-> coord
            (assoc-in [:levels idx :cache :top-down] td1)
            (cond-> (= 1 (long idx)) (assoc :top-down td1))))
      coord)))

(defn- update-topdown-refresh [coord step-data]
  (reduce (fn [c idx] (refresh-top-down-level c idx step-data))
          coord (range 1 (count (:levels coord)))))

(defn- reset-level [level]
  (assoc level
         :current (levels/empty-current)
         :cache {:efe nil}))

(defn- reset-episode [coord tick]
  (-> coord
      (update :levels (fn [levels] (mapv reset-level levels)))
      (assoc :active (levels/empty-active)
             :top-down (levels/empty-topdown)
             :goal-sdrs {})
      (assoc-in [:episode :just-reset?] true)
      (assoc-in [:episode :last-terminal-tick] tick)))

(defn- fresh-chain [coord fresh-micro]
  (loop [lvl 1 micro fresh-micro acc []]
    (if (>= (long lvl) (count (:levels coord)))
      acc
      (let [level (get-in coord [:levels lvl])
            basin (levels/mapped-basin level micro)]
        (if (nil? basin)
          acc
          (recur (inc (long lvl)) basin
                 (conj acc {:level-index lvl :basin basin
                            :micro micro})))))))

(defn- set-fresh-current [coord chain tick]
  (reduce (fn [c {:keys [level-index basin micro]}]
            (levels/set-current-basin
             c {:level-index level-index :basin basin
                :micro micro :tick tick}))
          coord chain))

(defn- select-fresh-levels [coord chain ctx]
  (reduce (fn [c {:keys [level-index]}]
            (select-for-level c {:level-index level-index :ctx ctx}))
          coord (reverse chain)))

(defn- start-fresh-episode [coord data]
  (let [tick (long (:tick data))
        fresh (or (:next-state-id data) (:prev-state-id data))
        c0 (-> coord
               (assoc-in [:clock :tick] tick)
               (assoc-in [:episode :just-reset?] false)
               (update-level0 data))
        chain (fresh-chain c0 fresh)
        c1 (set-fresh-current c0 chain tick)
        c2 (if (and (>= (count (:levels c1)) 2) (seq chain))
             (assoc-in c1 [:levels 1]
                       (accum-step (get-in c1 [:levels 1]) data))
             c1)]
    (-> (select-fresh-levels c2 chain data)
        (bump-dormant-ticks tick)
        (update-topdown-refresh data))))

(defn- terminal-level [level spec res]
  (let [model (:model res)]
    (-> level
        (assoc :semimarkov model
               :options (planner/option-records model))
        (update-in [:stats :ticks] (fnil inc 0))
        (cond-> (:relabel? res)
          (update-in [:stats :relabels] (fnil inc 0)))
        (add-relabel-adjacency spec res))))

(defn- close-terminal-level [coord idx data]
  (let [level (get-in coord [:levels idx])
        cur (:current level)
        basin (:basin cur)
        oid (:option cur)
        lvl1 (accum-step level data)]
    (if-not (and basin oid)
      (assoc-in coord [:levels idx] lvl1)
      (let [tick (long (:tick data))
            next-id (or (:next-state-id data) (:prev-state-id data))
            next-basin (or (levels/mapped-basin level next-id) basin)
            start (long (:sojourn-start-tick cur 0))
            tau (max 1 (- tick start))
            accum (get-in lvl1 [:current :accum])
            outcome (encode-outcome lvl1 accum)
            damage (max 0.0 (double (or (:damage accum) 0.0)))
            spec {:level-index idx
                  :prev-micro (or (:micro cur) (:last-micro cur))
                  :next-micro (or next-id (:micro cur))
                  :prev-basin basin :next-basin next-basin
                  :tick tick :ctx data :cfg (:config coord)
                  :oid oid :tau tau :outcome outcome
                  :target (:target cur) :kind (:kind cur)
                  :damage damage :terminal? true}
            res (interrupts/apply-boundary-model lvl1 spec)
            ev (assoc (termination-event (:current lvl1) spec)
                      :kind :option-terminated :cause :terminal-episode-end
                      :failure? (boolean (:failure? res))
                      :damage damage :relabel? (boolean (:relabel? res))
                      :relabel-option (:relabel-option res))]
        (-> coord
            (assoc-in [:levels idx] (terminal-level lvl1 spec res))
            (cond-> (:relabel? res) (levels/bump-stat :relabels 1))
            (levels/record-event ev))))))

(defn- terminal-episode-step [coord data]
  (let [tick (long (:tick data))
        c1 (assoc-in coord [:clock :tick] tick)
        c2 (reduce (fn [c idx] (close-terminal-level c idx data))
                   c1 (range 1 (count (:levels c1))))]
    (reset-episode c2 tick)))

(defn- step-pipeline [coord data]
  (let [tick (long (:tick data))
        c0 (-> coord
               (assoc-in [:clock :tick] tick)
               (consolidation/record-residual data)
               (interrupts/update-shock data))
        c1 (update-partitioner c0 (:prev-state-id data) (:next-state-id data))
        part (get-in c1 [:consolidation :partitioner])
        c2 (if (:partition part) (sync-level-from-partition c1 part) c1)
        c3 (update-level0 c2 data)
        c4 (if (>= (count (:levels c3)) 2) (process-level1 c3 data) c3)
        c5 (check-interrupts c4 data)
        c6 (consolidation/maybe-consolidate c5 data)]
    (-> c6
        (bump-dormant-ticks tick)
        (update-topdown-refresh data))))

(defn step
  "Advance coordinator one primitive runtime tick from step-data. Higher
  levels are touched only when a lower boundary crossing bubbles upward, an
  interrupt fires, or slow consolidation is due."
  [coord step-data]
  (hv/validate-header coord)
  (let [tick (inc (long (get-in coord [:clock :tick] 0)))
        data (assoc step-data :tick tick)
        result (cond
                 (:terminal? data) (terminal-episode-step coord data)
                 (get-in coord [:episode :just-reset?])
                 (start-fresh-episode coord data)
                 :else (step-pipeline coord data))]
    (hv/validate-header result)
    result))
