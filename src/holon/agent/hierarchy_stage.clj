(ns holon.agent.hierarchy-stage
  "Event-driven hierarchy stage: bounded event clock, boundary crossing
  detection, sojourn aggregation, top-down selection/projection and
  semi-Markov option updates over uniform DecisionLevels."
  (:require [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy-goals :as goals]
            [holon.agent.hierarchy-levels :as levels]
            [holon.agent.hierarchy-planner :as planner]
            [holon.agent.hierarchy-validation :as hv]
            [holon.agent.metastable :as metastable]
            [holon.agent.semimarkov :as sm]))

(set! *unchecked-math* true)

(defn- record-event [coord event]
  (let [max-e (long (get-in coord [:config :max-events] 128))
        events (vec (take-last max-e (conj (:events coord) event)))]
    (-> coord
        (assoc :events events)
        (assoc-in [:clock :event-clock]
                  (inc (long (get-in coord [:clock :event-clock] 0))))
        (assoc-in [:clock :last-event-tick] (long (:tick event)))
        (update-in [:stats :events-processed] (fnil inc 0)))))

(defn- bump-stat [coord k n]
  (update-in coord [:stats k] (fnil + 0) (long n)))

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

(defn- option-model-update [level spec]
  (let [model (:semimarkov level)
        oid (:oid spec)
        model1 (if (and (some? oid) (contains? (:options model) oid))
                 (sm/observe-option model (:prev-basin spec) oid
                                    (:next-basin spec) (:outcome spec)
                                    (:tau spec))
                 model)]
    (if (and (:prev-micro spec) (:prev-basin spec) (:next-basin spec)
             (not= (:prev-basin spec) (:next-basin spec)))
      (sm/update-portal model1 (:prev-basin spec) (:next-basin spec)
                        (:prev-micro spec))
      model1)))

(defn- termination-update [level spec cur]
  (let [oid (:option cur)
        tick (long (:tick spec))
        start (long (:sojourn-start-tick cur 0))
        tau (max 1 (- tick start))
        outcome (encode-outcome level (:accum cur))
        tspec (assoc spec :oid oid :tau tau :outcome outcome
                     :target (:target cur) :kind (:kind cur))
        model1 (option-model-update level tspec)
        ev (termination-event cur tspec)]
    [(-> level
         (assoc :semimarkov model1
                :options (planner/option-records model1))
         (update-in [:stats :boundary-crossings] (fnil inc 0))
         (update-in [:stats :ticks] (fnil inc 0)))
     ev]))

(declare select-for-level bubble-level)

(defn- terminate-option [coord spec]
  (let [idx (:level-index spec)
        level (get-in coord [:levels idx])
        cur (:current level)
        [level1 ev] (termination-update level spec cur)
        tick (long (:tick spec))]
    (-> coord
        (assoc-in [:levels idx] level1)
        (bump-stat :boundary-crossings 1)
        (record-event ev)
        (levels/set-current-basin {:level-index idx :basin (:next-basin spec)
                                   :micro (:next-micro spec) :tick tick})
        (select-for-level {:level-index idx :ctx (:ctx spec)}))))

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
   :confidence (get-in m [:level1 :confidence :efe-confidence])})

(defn- selection-coord [coord level-index basin m]
  (let [{:keys [level1 td sel gids bits]} m
        active {:top-level (long level-index) :level (long level-index)
                :basin basin :option (:option sel) :target (:target sel)}
        c1 (-> coord
                (assoc-in [:levels level-index] level1)
                (assoc-in [:levels level-index :cache :top-down] td)
                (assoc :goal-ids gids)
                (assoc-in [:goal-sdrs (long level-index)] bits)
                (assoc :active active)
                (bump-stat :top-down-applied 1))]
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
    (record-event coord1 (selection-event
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
    (bubble-level coord1 {:level-index (inc (long idx)) :prev cur
                          :next nxt :summary old-acc :ctx ctx})))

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
    (bubble-level coord1 {:level-index 2 :prev cur :next nxt
                          :summary old-acc :ctx ctx})))

(defn- advance-level1 [coord {:keys [prev next ctx]}]
  (let [level (get-in coord [:levels 1])
        cur (get-in level [:current :basin])
        nxt (levels/mapped-basin level next)
        tick (long (:tick ctx))]
    (cond
      (and (nil? cur) (nil? nxt)) coord
      (nil? cur) (init-basin-and-select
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

(defn- add-level1 [coord part]
  (let [lvl (levels/make-relational-level
             1 (:partition part)
             {:config (:config coord)
              :outcome-schema (get-in coord [:levels 0 :outcome-schema])
              :registry (:registry part)})]
    (-> coord
        (assoc :levels (conj (:levels coord) lvl))
        (update-in [:stats :dormant-ticks] assoc 1 0)
        (bump-stat :spawns 1)
        (record-event {:tick (long (get-in coord [:clock :tick] 0))
                       :level 1 :kind :level-spawned
                       :cause :partition}))))

(defn- replace-level1 [coord part]
  (let [idx 1
        old (get-in coord [:levels idx])
        new-part (:partition part)]
    (if (= (:micro->basin (:basin-map old)) (:micro->basin new-part))
      (assoc-in coord [:levels idx :registry] (:registry part))
      (let [lvl (assoc (levels/make-relational-level
                        idx new-part
                        {:config (:config coord)
                         :outcome-schema (:outcome-schema old)
                         :registry (:registry part)
                         :current-micro (get-in old [:current :micro])})
                       :confidence (:confidence old)
                       :stats (:stats old))]
        (assoc-in coord [:levels idx] lvl)))))

(defn- sync-level-from-partition [coord part]
  (let [levels (:levels coord)
        p (:partition part)]
    (cond
      (not= :partition (:status p)) coord
      (<= (count levels) 1) (add-level1 coord part)
      :else (-> (replace-level1 coord part)
                (assoc-in [:levels 1 :consolidation :evidence-count]
                          (long (:evidence-count part 0)))))))

(defn- update-partitioner [coord prev next]
  (let [part0 (get-in coord [:consolidation :partitioner])
        part (if (and prev next)
               (metastable/observe-transition part0 prev next)
               part0)]
    (-> coord
        (assoc-in [:consolidation :partitioner] part)
        (assoc-in [:consolidation :next-due-tick]
                  (long (:next-due-tick
                         part (:next-due-tick (:consolidation coord)))))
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

(defn- step-pipeline [coord data]
  (let [tick (long (:tick data))
        c0 (assoc-in coord [:clock :tick] tick)
        c1 (update-partitioner c0 (:prev-state-id data) (:next-state-id data))
        part (get-in c1 [:consolidation :partitioner])
        c2 (if (:partition part) (sync-level-from-partition c1 part) c1)
        c3 (update-level0 c2 data)
        c4 (if (>= (count (:levels c3)) 2) (process-level1 c3 data) c3)]
    (-> c4
        (bump-dormant-ticks tick)
        (update-topdown-refresh data))))

(defn step
  "Advance coordinator one primitive runtime tick from step-data. Higher
  levels are touched only when a lower boundary crossing bubbles upward."
  [coord step-data]
  (hv/validate-header coord)
  (let [tick (inc (long (get-in coord [:clock :tick] 0)))
        data (assoc step-data :tick tick)
        result (step-pipeline coord data)]
    (hv/validate-header result)
    result))
