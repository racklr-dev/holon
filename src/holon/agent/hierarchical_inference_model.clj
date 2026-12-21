(ns holon.agent.hierarchical-inference-model
  "Config validation, sparse model/sync/caps, emission potentials and
  observation log-potentials for hierarchical inference runtime integration."
  (:require [holon.agent.emission :as em]
            [holon.agent.grounding :as grounding]
            [holon.agent.inference :as inf]
            [holon.agent.inference-learning :as learn]
            [holon.agent.inference-model :as im]
            [holon.agent.inference-perception :as ip]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def schema-version 1)
(def modes #{:legacy :hierarchical})

(def defaults
  {:emission {:alpha0 1.0 :beta0 9.0 :forget 0.98 :count-prune 1.0e-12
              :support-threshold 1.0e-9 :pi-emit 1.0 :kbar nil
              :prob-floor 1.0e-12 :max-bits-per-state 256}
   :learner {:dwell-innovation 0.25 :coupling-prior 1.0
             :precision-sweeps 1 :update-precisions? true
             :update-coupling? true :coupling-forget 0.99
             :coupling-prune 1.0e-12 :max-sweeps 1 :min-pi 0.05
             :max-pi 5.0 :step-size 0.2 :backtracks 4 :lambda 0.2
             :grad-tol 1.0e-8}
   :learn? true :max-states 16 :max-basins 16
   :max-coupling-entries 256 :max-observe-bits 64
   :novelty-prior 0.05 :channel-weights {}
   :diffusion-steps 8 :diffusion-decay 0.85
   :control {:target-weight 1.0 :portal-weight 0.5
             :shock-gate 0.05 :negative-recovery-weight 1.0}
   :combine {:log-habitual-weight 1.0 :log-habitual-warmup 0.0
             :log-efe-precision 1.0 :log-efe-temperature 1.0
             :log-precision-floor 0.0 :log-arbiter-precision 1.0
             :log-skill-weight 1.0 :log-prob-floor 1.0e-12}
   :ablate {:emission? true :coupling? true :precision? true
            :goal? true :shuffle-goal? false :control? true}})

(def ^:private model-opt-keys
  [:pi0 :lambda :min-pi :max-pi :step-size :backtrack-factor
   :max-backtracks :max-sweeps :grad-tol :coupling-forget :coupling-prune])

(defn- invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-hierarchical-inference} data))))

(defn- check-int! [k v lo hi]
  (when-not (and (integer? v) (<= (long lo) (long v) (long hi)))
    (invalid! (str k " out of bounds")
              {:field k :value v :min lo :max hi}))
  (long v))

(defn- check-bool! [k v]
  (when-not (boolean? v)
    (invalid! (str k " must be boolean") {:field k :value v}))
  v)

(defn- merge-nested [base over]
  (reduce-kv (fn [m k v]
               (if (and (map? v) (map? (get m k)))
                 (assoc m k (merge-nested (get m k) v))
                 (assoc m k v)))
             base (or over {})))

(defn- check-emission-opts [e]
  (check-int! :max-bits-per-state (:max-bits-per-state e) 1 1000000)
  (im/validate-hyper-number :forget (:forget e) #(<= 0.0 % 1.0))
  (im/validate-hyper-number :alpha0 (:alpha0 e) pos?)
  (im/validate-hyper-number :beta0 (:beta0 e) pos?)
  (im/validate-hyper-number :count-prune (:count-prune e) #(>= % 0.0))
  (im/validate-hyper-number :support-threshold
                            (:support-threshold e) #(>= % 0.0))
  (im/validate-hyper-number :pi-emit (:pi-emit e) pos?)
  (im/validate-hyper-number :prob-floor (:prob-floor e) pos?)
  (when (some? (:kbar e))
    (im/validate-hyper-number :kbar (:kbar e) pos?))
  e)

(defn- check-learner-opts [l]
  (im/validate-hyper-number :dwell-innovation
                            (:dwell-innovation l) #(<= 0.0 % 1.0))
  (im/validate-hyper-number :coupling-prior (:coupling-prior l) pos?)
  (when-not (and (integer? (:precision-sweeps l))
                 (not (neg? (long (:precision-sweeps l)))))
    (invalid! ":precision-sweeps must be a non-negative integer"
              {:value (:precision-sweeps l)}))
  (check-int! :max-sweeps (:max-sweeps l) 1 8)
  (im/validate-hyper-number :coupling-forget
                            (:coupling-forget l) #(<= 0.0 % 1.0))
  (im/validate-hyper-number :coupling-prune (:coupling-prune l) #(>= % 0.0))
  (im/validate-hyper-number :min-pi (:min-pi l) pos?)
  (im/validate-hyper-number :max-pi (:max-pi l)
                            #(>= % (double (:min-pi l))))
  l)

(defn- check-caps [cfg]
  (doseq [[k lo hi] [[:max-states 1 256] [:max-basins 1 64]
                     [:max-coupling-entries 1 100000]
                     [:max-observe-bits 1 4096]
                     [:diffusion-steps 0 64]]]
    (check-int! k (get cfg k) lo hi))
  cfg)

(defn- check-control [cfg]
  (let [c (:control cfg)]
    (im/validate-hyper-number :target-weight (:target-weight c) #(>= % 0.0))
    (im/validate-hyper-number :portal-weight (:portal-weight c) #(>= % 0.0))
    (im/validate-hyper-number :shock-gate (:shock-gate c) #(<= 0.0 % 1.0))
    (im/validate-hyper-number :negative-recovery-weight
                              (:negative-recovery-weight c) #(>= % 0.0))
    (im/validate-hyper-number :diffusion-decay
                              (:diffusion-decay cfg) #(<= 0.0 % 1.0))
    (im/validate-hyper-number :novelty-prior
                              (:novelty-prior cfg) #(<= 0.0 % 1.0))
    cfg))

(defn- check-ablate [cfg]
  (doseq [k [:emission? :coupling? :precision? :goal?
             :shuffle-goal? :control?]]
    (check-bool! k (get-in cfg [:ablate k])))
  cfg)

(defn- learner-flags [cfg l]
  (assoc l
         :update-precisions?
         (and (boolean (:learn? cfg))
              (boolean (:update-precisions? l))
              (boolean (get-in cfg [:ablate :precision?])))
         :update-coupling?
         (and (boolean (:learn? cfg))
              (boolean (:update-coupling? l))
              (boolean (get-in cfg [:ablate :coupling?])))))

(defn normalize-config
  "Validate hierarchical-inference config merged from runtime cfg over defaults."
  [cfg]
  (let [over (:hierarchical-inference (or cfg {}))]
    (when-not (or (nil? over) (map? over))
      (invalid! ":hierarchical-inference must be a map" {:value over}))
    (let [m (merge-nested defaults over)]
      (when-not (map? (:emission m))
        (invalid! ":emission must be a map" {}))
      (when-not (map? (:combine m))
        (invalid! ":combine must be a map" {}))
      (check-caps m)
      (check-emission-opts (:emission m))
      (check-learner-opts (:learner m))
      (check-control m)
      (check-ablate m)
      (update m :learner #(learner-flags m %)))))

(defn inference-mode [cfg]
  (let [mode (get (or cfg {}) :inference-mode :legacy)]
    (when-not (contains? modes mode)
      (invalid! ":inference-mode must be :legacy or :hierarchical"
                {:value mode}))
    mode))

(defn observation-state-id
  "Best current observation state identifier from runtime ctx."
  [ctx]
  (let [state-fn (get-in ctx [:config :grounding :state-fn])
        eo (:env-observation ctx)]
    (or (when state-fn (state-fn ctx))
        (:state-id eo) (:decision-state eo)
        (:scope-fine-id ctx) (get-in ctx [:grounding :current-id]))))

(defn index-map [ids]
  (into {} (map-indexed (fn [i id] [id (long i)]) ids)))

(defn- state-id-at [registry i]
  (if (and registry (some? (grounding/state-id registry i)))
    (grounding/state-id registry i)
    (long i)))

(defn- level-ids [hierarchy idx]
  (vec (canon/sort-canonical
        (keys (get-in hierarchy [:levels idx :basin-map :basin->micros] {})))))

(defn chain-ids [hierarchy registry states]
  (loop [idx 1 acc [(vec (for [i (range (long states))]
                           (state-id-at registry i)))]]
    (if (>= idx (count (:levels hierarchy [])))
      acc
      (let [ids (level-ids hierarchy idx)]
        (if (seq ids) (recur (inc idx) (conj acc ids)) acc)))))

(defn chain-partitions [hierarchy n]
  (vec (for [idx (range n)]
         (when (pos? idx) (get-in hierarchy [:levels idx :basin-map])))))

(defn edge-parent-map [partitions l child-ids]
  (let [m2b (get-in (get partitions (inc l)) [:micro->basin] {})]
    (into {} (keep (fn [c] (when-let [p (get m2b c)] [c p]))) child-ids)))

(defn uniform-log-G [sizes]
  (vec (for [l (range (dec (count sizes)))
             :let [nc (long (nth sizes l)) np (long (nth sizes (inc l)))]]
         (vec (repeat np (vec (repeat nc (- (Math/log nc)))))))))

(defn- model-base-opts [cfg]
  (let [l (:learner cfg)]
    {:sizes [1] :precisions 1.0 :pi0 1.0 :lambda (:lambda l)
     :min-pi (:min-pi l) :max-pi (:max-pi l) :step-size (:step-size l)
     :backtrack-factor 0.5 :max-backtracks (:backtracks l)
     :max-sweeps (:max-sweeps l) :grad-tol (:grad-tol l)
     :coupling-forget (:coupling-forget l)
     :coupling-prune (:coupling-prune l)}))

(defn- build-model [sizes counts precs cfg]
  (let [prior (get-in cfg [:learner :coupling-prior] 1.0)
        lg (if (get-in cfg [:ablate :coupling?] true)
             (inf/coupling-log-G {:sizes sizes} counts prior)
             (uniform-log-G sizes))]
    (inf/make-model
     (merge (model-base-opts cfg)
            {:sizes sizes :log-G lg :coupling-counts counts
             :precisions (vec precs)}))))

(defn- seed-counts [partitions ids cfg]
  (vec (for [l (range (dec (count ids)))
             :let [part (get partitions (inc l))]]
         (if (and part (get-in cfg [:ablate :coupling?] true))
           (ip/seed-coupling-counts part (nth ids l) (nth ids (inc l)))
           {}))))

(defn- make-learner [model cfg]
  (let [l (:learner cfg)]
    (learn/make-learner
     {:model model :dwell-innovation (:dwell-innovation l)
      :coupling-prior (:coupling-prior l)
      :precision-sweeps (:precision-sweeps l)
      :update-precisions? (:update-precisions? l)
      :update-coupling? (:update-coupling? l)})))

(defn make-state
  "Create the initial :inference state block for hierarchical inference mode.
  Options: :runtime-config, :action-model, :width (feature-space width),
  :registry (grounding registry), :hierarchy (coordinator or nil)."
  [opts]
  (let [cfg (normalize-config (:runtime-config opts))
        width (check-int! :width (:width opts) 1 1000000)
        states (check-int! :states (or (:states (:action-model opts)) 1) 1 256)
        ids (chain-ids (:hierarchy opts) (:registry opts) states)
        parts (chain-partitions (:hierarchy opts) (count ids))
        sizes (mapv count ids)
        counts (seed-counts parts ids cfg)
        model (build-model sizes counts (repeat (dec (count sizes)) 1.0) cfg)
        emission (em/make-model
                  (merge (dissoc (:emission cfg) :max-bits-per-state)
                         {:width width}))]
    {:schema-version schema-version :type :hierarchical-inference
     :config cfg :width width :emission emission
     :learner (make-learner model cfg)
     :state-ids (first ids) :level-ids ids :partitions parts
     :timestep 0 :last-observed-state nil :pending-signals nil
     :last-metrics nil :last-decision nil}))

(defn- valid-emission? [m]
  (and (map? m) (pos? (long (:width m 0))) (map? (:states m))))

(defn validate-state [s]
  (when-not (and (map? s) (= schema-version (:schema-version s))
                 (= :hierarchical-inference (:type s)))
    (invalid! "invalid hierarchical inference state" {:state s}))
  (when-not (valid-emission? (:emission s))
    (invalid! "invalid inference emission model" {}))
  (let [m (get-in s [:learner :model])]
    (when-not (map? m) (invalid! "inference learner missing model" {}))
    (inf/make-model m)
    (when-not (and (sequential? (:state-ids s))
                   (sequential? (:level-ids s))
                   (sequential? (:partitions s)))
      (invalid! "inference chain fields malformed" {})))
  s)

(defn- cap-count-map [m limit]
  (if (<= (count m) (long limit))
    m
    (into {} (take (long limit)
                   (sort-by (fn [[k v]] [(- (double v)) (canon/canonical-key k)]) m)))))

(defn- cap-coupling-counts [counts limit]
  (let [entries (for [[l m] (map-indexed vector counts) [k v] m] [l k (double v)])
        kept (take (long limit)
                   (sort-by (fn [[l k v]]
                              [(- (double v)) (long l) (canon/canonical-key k)])
                            entries))]
    (reduce (fn [acc [l k v]] (assoc-in acc [l k] v))
            (vec (repeat (count counts) {})) kept)))

(defn- cap-emission-node [model node max-bits]
  (let [counts (:counts node {})
        capped (cap-count-map counts max-bits)]
    (if (= capped counts)
      node
      (let [n (double (:n node 0.0))]
        {:n n :counts capped :Z (em/baseline-Z model n capped)}))))

(defn- emission-opts-from [model]
  (select-keys model [:width :alpha0 :beta0 :forget :count-prune
                      :support-threshold :pi-emit :kbar :prob-floor]))

(defn- cap-emission [model max-bits]
  (let [states' (into {} (for [[sid node] (:states model)]
                           [sid (cap-emission-node model node max-bits)]))]
    (if (= states' (:states model))
      model
      (em/make-model (merge (emission-opts-from model)
                            {:states states'
                             :observations (:observations model)})))))

(defn- model-with-counts [model counts cfg]
  (let [prior (get-in cfg [:learner :coupling-prior] 1.0)
        lg (if (get-in cfg [:ablate :coupling?] true)
             (inf/coupling-log-G model counts prior)
             (uniform-log-G (:sizes model)))]
    (inf/make-model
     (merge (select-keys model model-opt-keys)
            {:sizes (:sizes model) :log-G lg :precisions (:precisions model)
             :coupling-counts counts}))))

(defn cap-model [model cfg]
  (let [counts (cap-coupling-counts (:coupling-counts model)
                                    (long (:max-coupling-entries cfg)))]
    (if (= counts (:coupling-counts model))
      model
      (model-with-counts model counts cfg))))

(defn- old-chain [inf]
  {:ids (:level-ids inf) :partitions (:partitions inf)})

(defn- new-chain [hierarchy registry states]
  (let [ids (chain-ids hierarchy registry states)]
    {:ids ids :partitions (chain-partitions hierarchy (count ids))}))

(defn- mapped-parents [old-pid ctx]
  (let [cs (get (:children-by-parent ctx) old-pid [])
        pis (keep #(some-> (get (:new-parent-map ctx) %)
                           (get (:new-parent-index ctx))) cs)
        uniq (vec (distinct pis))]
    (if (seq uniq)
      uniq
      (if-let [i (get (:new-parent-index ctx) old-pid)] [(long i)] []))))

(defn- remap-entry [entry ctx]
  (let [old-pid (get (:old-parent-ids ctx) (:p entry))
        old-cid (get (:old-child-ids ctx) (:c entry))
        nci (get (:new-child-index ctx) old-cid)
        targets (when (some? nci) (mapped-parents old-pid ctx))
        share (/ (double (:v entry)) (double (max 1 (count targets))))]
    (when (some? nci)
      (for [npi targets] [[(long npi) (long nci)] share]))))

(defn- remap-context [old-chain new-chain l]
  (let [oc (nth (:ids old-chain) l)
        op (nth (:ids old-chain) (inc l))
        nc (nth (:ids new-chain) l)
        np (nth (:ids new-chain) (inc l))
        old-pm (edge-parent-map (:partitions old-chain) l oc)
        new-pm (edge-parent-map (:partitions new-chain) l nc)]
    {:old-child-ids oc :old-parent-ids op :new-child-index (index-map nc)
     :new-parent-index (index-map np) :new-parent-map new-pm
     :children-by-parent (reduce (fn [m c]
                                   (if-let [p (get old-pm c)]
                                     (update m p (fnil conj []) c) m))
                                 {} oc)}))

(defn- remap-edge-counts [old-counts old-chain new-chain l]
  (let [ctx (remap-context old-chain new-chain l)]
    (reduce-kv
     (fn [acc [p c] v]
       (reduce (fn [a [k share]] (update a k (fnil + 0.0) (double share)))
               acc (remap-entry {:p p :c c :v v} ctx)))
     {} old-counts)))

(defn- edge-counts [old-model old-chain new-chain l]
  (let [cfg (:cfg new-chain)
        old-edges (dec (count (:ids old-chain)))]
    (cond
      (and old-model (< l old-edges))
      (remap-edge-counts (get-in old-model [:coupling-counts l] {})
                         old-chain new-chain l)
      (and (get-in cfg [:ablate :coupling?] true)
           (get (:partitions new-chain) (inc l)))
      (ip/seed-coupling-counts (get (:partitions new-chain) (inc l))
                               (nth (:ids new-chain) l)
                               (nth (:ids new-chain) (inc l)))
      :else {})))

(defn- rebuild-learner [learner old-c new-c]
  (let [cfg (:cfg new-c)
        old-model (:model learner)
        edges (dec (count (:ids new-c)))
        sizes (mapv count (:ids new-c))
        counts (vec (for [l (range edges)] (edge-counts old-model old-c new-c l)))
        precs (vec (take edges (concat (:precisions old-model []) (repeat 1.0))))
        m2 (cap-model (build-model sizes counts precs cfg) cfg)]
    (-> learner
        (assoc :model m2 :last-result nil)
        (assoc-in [:metrics :precision] (:precisions m2)))))

(defn- transfer-level1 [learner old-c new-c]
  (let [cfg (:cfg new-c)
        old-part (get (:partitions old-c) 1)
        new-part (get (:partitions new-c) 1)
        old-ids (:ids old-c)
        new-ids (:ids new-c)
        same-children? (= (get old-ids 0) (get new-ids 0))
        can? (and (get-in cfg [:ablate :coupling?] true) old-part new-part
                  same-children? (= 2 (count old-ids))
                  (= 2 (count new-ids)) (not= old-part new-part))]
    (when can?
      (let [l1 (learn/transfer-across-partition
                learner {:old-partition old-part :old-parents (get old-ids 1)
                         :new-partition new-part :new-parents (get new-ids 1)
                         :edge 0})
            m (:model l1)
            m2 (cap-model (model-with-counts m (:coupling-counts m) cfg) cfg)]
        (-> l1 (assoc :model m2 :last-result nil)
            (assoc-in [:metrics :precision] (:precisions m2)))))))

(defn- same-chain? [old-c new-c]
  (and (= (:ids old-c) (:ids new-c))
       (= (:partitions old-c) (:partitions new-c))))

(defn sync-state [inf ctx]
  (let [cfg (:config inf)
        hierarchy (:hierarchy ctx)
        am (or (:action-model (:regions ctx))
               (get-in ctx [:beliefs :action-model]))
        states (long (or (:states am) 1))
        old-c (old-chain inf)
        new-c (assoc (new-chain hierarchy (get-in ctx [:grounding :registry]) states)
                     :cfg cfg)]
    (if (same-chain? old-c new-c)
      (assoc inf :state-ids (first (:ids new-c)))
      (let [learner (:learner inf)
            learner' (or (transfer-level1 learner old-c new-c)
                         (rebuild-learner learner old-c new-c))]
        (assoc inf :learner learner'
               :state-ids (first (:ids new-c))
               :level-ids (:ids new-c)
               :partitions (:partitions new-c))))))

(defn marginal-vector [inf l]
  (let [ms (:marginals (:last-result (:learner inf)))
        ids (nth (:level-ids inf) l)
        m (when (and (sequential? ms) (< (long l) (count ms))) (nth ms l))]
    (when (and (sequential? m) (= (count m) (count ids))) (mapv double m))))

(defn prev-q-map [inf l]
  (let [ids (nth (:level-ids inf) l)
        n (count ids)
        m (marginal-vector inf l)]
    (if (and m (pos? (reduce + 0.0 m)))
      (zipmap ids m)
      (into {} (map (fn [id] [id (/ 1.0 (double (max 1 n)))]) ids)))))

(defn observe-bits [inf ctx]
  (let [bits (or (:features ctx) (:spatial-columns ctx) [])
        w (long (:width inf))
        cap (long (get-in (:config inf) [:max-observe-bits]))]
    (vec (take cap (sort (distinct (filter #(and (integer? %)
                                                  (<= 0 (long %) (dec w))) bits)))))))

(defn- uniform-emission [width]
  (em/make-model {:width width :alpha0 1.0 :beta0 1.0 :kbar 1.0}))

(defn- region-channels [ctx]
  (let [regs (get-in ctx [:runtime :regions :regions] {})
        first-r (some-> (first (sort-by (comp pr-str key) regs)) second)]
    (or (:channels first-r) {})))

(defn- channel-options [ctx cfg]
  (let [channels (region-channels ctx)
        raw (or (get-in ctx [:env-observation :channels]) {})
        allowed? (fn [[cid v]]
                   (let [node (get channels cid)
                         k (long (or (:K node) 0))]
                     (and node (> k 1) (integer? v)
                          (<= 0 (long v) (dec k)))))
        obs (into {} (filter allowed? raw))]
    (when (seq obs)
      {:channels channels :observations obs
       :weights (or (:channel-weights cfg) {})})))

(defn- action-id [ctx]
  (let [a (:action (:last-transition ctx))]
    (cond
      (integer? a) (long a)
      (and (sequential? (:prev-action ctx)) (seq (:prev-action ctx)))
      (long (first (:prev-action ctx)))
      :else nil)))

(defn action-model-of [ctx]
  (or (:action-model (:regions ctx))
      (get-in ctx [:beliefs :action-model])))

(defn- level0-psi [inf cfg ctx bits]
  (let [em-used (if (get-in cfg [:ablate :emission?] true)
                  (:emission inf) (uniform-emission (:width inf)))
        base (merge {:emission em-used :states (:state-ids inf) :bits bits
                     :floor (get-in cfg [:emission :prob-floor] 1.0e-12)}
                    (channel-options ctx cfg))
        am (action-model-of ctx)
        action (action-id ctx)]
    (if (and am action)
      (ip/level0-log-psi
       (assoc base :action-model am :action action :prev-q (prev-q-map inf 0)))
      (ip/level0-log-psi base))))

(defn- higher-psi [inf cfg ctx]
  (for [l (range 1 (count (:level-ids inf)))
        :let [sm-model (get-in ctx [:hierarchy :levels l :semimarkov])
              ids (nth (:level-ids inf) l)]]
    (if (and sm-model (seq ids))
      (ip/semimarkov-log-prior
       {:semimarkov sm-model :states ids :prev-q (prev-q-map inf l)
        :floor (get-in cfg [:emission :prob-floor] 1.0e-12)})
      (vec (repeat (count ids) 0.0)))))

(defn build-log-psi [inf cfg ctx bits]
  (into [(level0-psi inf cfg ctx bits)] (higher-psi inf cfg ctx)))

(defn novelty-mass [inf cfg bits]
  (let [em-model (if (get-in cfg [:ablate :emission?] true)
                   (:emission inf) (uniform-emission (:width inf)))
        ids (:state-ids inf)
        n (count ids)
        prior (double (:novelty-prior cfg 0.05))
        ll-known (em/log-likelihoods em-model ids bits)
        lp-known (if (pos? n)
                   (Math/log (max 1.0e-12 (/ (- 1.0 prior) (double n)))) 0.0)
        lls (concat (when (pos? n)
                      (for [id ids] (+ (double (get ll-known id 0.0)) lp-known)))
                    [(+ (em/novelty-log-likelihood em-model bits)
                        (Math/log (max 1.0e-12 prior)))])
        z (inf/log-sum-exp lls)
        nov (double (last lls))]
    (if (canon/finite-number? z)
      (max 0.0 (min 1.0 (Math/exp (- nov z))))
      0.0)))

(defn update-emission [inf cfg bits result]
  (if-not (and (:learn? cfg) (get-in cfg [:ablate :emission?] true))
    (:emission inf)
    (let [q0 (first (:marginals result))
          ids (:state-ids inf)
          reps (into {} (keep-indexed (fn [i q]
                                        (when (> (double q) 0.0)
                                          [(nth ids i) (double q)]))
                                      q0))
          em1 (if (seq reps)
                (em/update (:emission inf) bits reps
                           {:forget (get-in cfg [:emission :forget])
                            :support-threshold
                            (get-in cfg [:emission :support-threshold])
                            :count-prune (get-in cfg [:emission :count-prune])})
                (:emission inf))]
      (cap-emission em1 (long (get-in cfg [:emission :max-bits-per-state]))))))

