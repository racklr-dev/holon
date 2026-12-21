(ns holon.agent.semimarkov-validation
  "Validation and construction checks for sparse Semi-Markov models."
  (:require [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def schema-version 1)
(def duration-defaults {:shape 1.0 :rate 1.0})

(defn bad! [msg data]
  (throw (ex-info msg (merge {:error :invalid-semimarkov} data))))

(defn factored?
  "True for a factored-modality semimarkov model."
  [model]
  (and (map? model) (= :factored (:mode model))))

(defn check-modality [m]
  (when-not (and (map? m) (keyword? (:id m))
                 (integer? (:K m)) (pos? (long (:K m))))
    (bad! "semimarkov modality requires keyword :id and positive integer :K"
          {:modality m}))
  (when (contains? m :precision)
    (when-not (and (canon/finite-number? (:precision m))
                   (>= (double (:precision m)) 0.0))
      (bad! "semimarkov modality precision must be finite non-negative"
            {:modality m})))
  (select-keys m [:id :type :K :precision]))

(defn normalize-modalities [raw]
  (when-not (and (sequential? raw) (seq raw))
    (bad! "factored model requires non-empty :modalities" {:modalities raw}))
  (let [mods (mapv check-modality raw)
        ids (mapv :id mods)]
    (when-not (= (count ids) (count (distinct ids)))
      (bad! "semimarkov modality ids must be distinct" {:modalities raw}))
    mods))

(defn modality-by-id [mods]
  (into {} (map (juxt :id identity) mods)))

(defn check-factor [factor label]
  (try
    (canon/check-factor factor label)
    (catch Exception _e
      (bad! (str label " factor must be in [0,1]") {:factor factor}))))

(defn normalize-duration-prior [dp]
  (let [dp (merge duration-defaults (or dp {}))
        shape (double (:shape dp))
        rate (double (:rate dp))]
    (when-not (and (canon/finite-number? shape) (pos? shape)
                   (canon/finite-number? rate) (pos? rate))
      (bad! "duration prior requires positive finite shape/rate"
            {:duration-prior dp}))
    {:shape shape :rate rate}))

(defn validate-count-map [m label]
  (when-not (map? m)
    (bad! "count row must be a map" {:row label :value m}))
  (doseq [[k v] m]
    (when-not (and (canon/finite-number? v) (>= (double v) 0.0))
      (bad! "count must be finite non-negative" {:row label :key k :value v}))))

(defn validate-duration-node [node label prior]
  (when-not (map? node)
    (bad! "duration node must be a map" {:row label :value node}))
  (doseq [k [:shape :rate :prior-shape :prior-rate]]
    (let [v (get node k)]
      (when-not (and (canon/finite-number? v) (pos? (double v)))
        (bad! "duration node shape/rate must be positive finite"
              {:row label :key k :value v}))))
  (let [obs (get node :observations 0)]
    (when-not (and (integer? obs) (not (neg? (long obs))))
      (bad! "duration observations must be non-negative integer"
            {:row label :observations obs})))
  (when prior
    (let [dp (normalize-duration-prior prior)]
      (when-not (and (== (double (:prior-shape node)) (double (:shape dp)))
                     (== (double (:prior-rate node)) (double (:rate dp))))
        (bad! "duration node prior fields disagree with prior"
              {:row label :node node :prior prior}))))
  node)

(defn- check-header [model]
  (when-not (and (map? model)
                 (= schema-version (:schema-version model))
                 (= :semi-markov-model (:type model)))
    (bad! "expected semi-markov model" {:model model})))

(defn- check-outcome-mode [model]
  (if (factored? model)
    (do
      (when (some? (:outcomes model))
        (bad! "factored model must not carry flat :outcomes" {:outcomes (:outcomes model)}))
      (when-not (= (normalize-modalities (:modalities model))
                   (vec (:modalities model)))
        (bad! "factored model modalities malformed" {:modalities (:modalities model)})))
    (when-not (and (integer? (:outcomes model))
                   (pos? (long (:outcomes model))))
      (bad! "outcomes must be positive integer" {:outcomes (:outcomes model)}))))

(defn- check-scalars [model]
  (check-outcome-mode model)
  (when-not (and (integer? (:max-degree model))
                 (pos? (long (:max-degree model))))
    (bad! "max-degree must be positive integer" {:max-degree (:max-degree model)}))
  (when-not (and (canon/finite-number? (:prior model))
                 (pos? (double (:prior model))))
    (bad! "prior must be positive finite" {:prior (:prior model)}))
  (when-not (and (canon/finite-number? (:forget model))
                 (<= 0.0 (double (:forget model)) 1.0))
    (bad! "forget must be in [0,1]" {:forget (:forget model)})))

(defn- check-universe [model]
  (let [universe (:state-universe model)]
    (when (some? universe)
      (when-not (sequential? universe)
        (bad! "state universe must be sequential" {:states universe}))
      (doseq [s universe]
        (when (nil? s) (bad! "state id cannot be nil" {}))))))

(defn option-id [kind source target]
  (case kind
    :stay [:option :stay source]
    :reach [:option :reach source target]
    (bad! "unknown option kind" {:kind kind})))

(defn stay-option-id [source] (option-id :stay source source))
(defn reach-option-id [source target] (option-id :reach source target))

(defn- assert-option! [model [state oid] what]
  (when-not (contains? (:options model) oid)
    (bad! (str what " uses unknown option") {:state state :option oid})))

(defn- check-option-record [oid opt universe-set]
  (when-not (and (vector? oid) (map? opt))
    (bad! "option must have vector id and map record"
          {:option oid :record opt}))
  (when-not (contains? #{:stay :reach} (:kind opt))
    (bad! "option kind invalid" {:option oid :kind (:kind opt)}))
  (when-not (= oid (option-id (:kind opt) (:source opt) (:target opt)))
    (bad! "option id disagrees with record" {:option oid :record opt}))
  (when (and universe-set (not (contains? universe-set (:source opt))))
    (bad! "option source outside state universe" {:option oid}))
  (when (and universe-set (not (contains? universe-set (:target opt))))
    (bad! "option target outside state universe" {:option oid})))

(defn- check-options [model universe-set]
  (doseq [[oid opt] (:options model)]
    (check-option-record oid opt universe-set)))

(defn- check-state-option-list [model state opts]
  (let [md (long (:max-degree model))]
    (when-not (sequential? opts)
      (bad! "state options must be a vector" {:state state :options opts}))
    (when (> (count opts) md)
      (bad! "state option count exceeds max-degree"
            {:state state :count (count opts) :max-degree md}))
    (doseq [oid opts]
      (let [opt (get-in model [:options oid])]
        (when-not opt
          (bad! "state option missing from options map"
                {:state state :option oid}))
        (when-not (= state (:source opt))
          (bad! "state option source mismatch"
                {:state state :option oid :source (:source opt)}))))))

(defn- check-state-options [model]
  (doseq [[state opts] (:state-options model)]
    (check-state-option-list model state opts)))

(defn- check-transition-row [model [state oid :as k] row universe-set]
  (assert-option! model k "transition row")
  (validate-count-map row [:transition state oid])
  (doseq [next-state (keys row)]
    (when (and universe-set (not (contains? universe-set next-state)))
      (bad! "transition target outside state universe"
            {:state state :option oid :next-state next-state}))))

(defn- check-transition-counts [model universe-set]
  (doseq [[k row] (:transition-counts model)]
    (check-transition-row model k row universe-set)))

(defn- check-outcome-row [model [state oid :as k] row]
  (let [O (long (:outcomes model))]
    (assert-option! model k "outcome row")
    (validate-count-map row [:outcome state oid])
    (doseq [o (keys row)]
      (when-not (and (integer? o) (<= 0 (long o) (dec O)))
        (bad! "outcome index out of range"
              {:state state :option oid :outcome o :outcomes O})))))

(defn- check-outcome-counts [model]
  (when-not (factored? model)
    (doseq [[k row] (:outcome-counts model)]
      (check-outcome-row model k row))))

(defn- modality-row-check [model k row]
  (let [mods (modality-by-id (:modalities model))]
    (assert-option! model k "outcome row")
    (when-not (map? row)
      (bad! "modality count row must be a map" {:row k :value row}))
    (doseq [[mid cell] row]
      (let [m (get mods mid)]
        (when-not m
          (bad! "modality count row has unknown modality"
                {:row k :modality mid}))
        (validate-count-map cell [:modality (first k) (second k) mid])
        (let [K (long (:K m))]
          (doseq [o (keys cell)]
            (when-not (and (integer? o) (<= 0 (long o) (dec K)))
              (bad! "modality outcome index out of range"
                    {:row k :modality mid :outcome o :K K}))))))))

(defn- check-modality-counts [model]
  (when (factored? model)
    (doseq [[k row] (:modality-outcome-counts model)]
      (modality-row-check model k row))))

(defn- check-failures-damage [model]
  (doseq [[k v] (:failure-counts model)]
    (assert-option! model k "failure row")
    (when-not (and (canon/finite-number? v) (>= (double v) 0.0))
      (bad! "failure count must be finite non-negative"
            {:state (first k) :option (second k) :value v})))
  (doseq [[k v] (:damage-totals model)]
    (assert-option! model k "damage row")
    (when-not (canon/finite-number? v)
      (bad! "damage total must be finite"
            {:state (first k) :option (second k) :value v}))))

(defn- check-portals [model]
  (doseq [[[source target] row] (:portals model)]
    (when-not (map? row)
      (bad! "portal row must be a map" {:source source :target target}))
    (validate-count-map row [:portal source target])))

(defn- check-duration-row [model [state oid :as k] node prior]
  (assert-option! model k "duration row")
  (validate-duration-node node [:duration state oid] prior))

(defn- check-durations [model prior]
  (doseq [[k node] (:durations model)]
    (check-duration-row model k node prior)))

(defn- check-observations [model]
  (let [obs (:observations model 0)]
    (when-not (and (integer? obs) (not (neg? (long obs))))
      (bad! "observations must be non-negative integer"
            {:observations (:observations model)}))))

(defn validate-model
  "Validate and return model; throws deterministic :invalid-semimarkov errors."
  [model]
  (check-header model)
  (check-scalars model)
  (let [universe (:state-universe model)
        universe-set (when universe (set universe))]
    (check-universe model)
    (when-not (map? (:duration-prior model))
      (bad! "duration prior must be a map" {:duration-prior (:duration-prior model)}))
    (let [dp (normalize-duration-prior (:duration-prior model))]
      (check-options model universe-set)
      (check-state-options model)
      (check-transition-counts model universe-set)
      (check-outcome-counts model)
      (check-modality-counts model)
      (check-failures-damage model)
      (check-portals model)
      (check-durations model dp)
      (check-observations model)
      model)))

(defn model-states [model]
  (let [from-opts (mapcat (fn [[_ o]] [(:source o) (:target o)]) (:options model))
        from-rows (mapcat (fn [[[s _] row]] (cons s (keys row)))
                          (:transition-counts model))
        from-portals (mapcat (fn [[[u v] _]] [u v]) (:portals model))]
    (canon/sort-canonical
     (concat (:state-universe model)
             (keys (:state-options model))
             from-opts from-rows from-portals))))

(defn state-known? [model state]
  (if (some? (:state-universe model))
    (contains? (set (:state-universe model)) state)
    (or (contains? (set (keys (:state-options model))) state)
        (contains? (set (model-states model)) state))))

(defn check-option! [model state oid]
  (let [opt (get-in model [:options oid])]
    (when-not opt
      (bad! "unknown option" {:option oid}))
    (when-not (= state (:source opt))
      (bad! "option does not belong to state" {:state state :option oid}))
    opt))

(defn- parse-universe [states state-universe]
  (let [universe (or state-universe states)]
    (when (some? universe)
      (when-not (sequential? universe)
        (bad! "state universe must be sequential" {:states universe}))
      (canon/sort-canonical universe))))

(defn- check-construction-ints [outcomes max-degree]
  (when-not (and (integer? outcomes) (pos? (long outcomes)))
    (bad! "outcomes must be a positive integer" {:outcomes outcomes}))
  (when-not (and (integer? max-degree) (pos? (long max-degree)))
    (bad! "max-degree must be a positive integer" {:max-degree max-degree})))

(defn- check-construction-ranges [prior forget]
  (when-not (and (canon/finite-number? prior) (pos? (double prior)))
    (bad! "prior must be positive finite" {:prior prior}))
  (when-not (and (canon/finite-number? forget) (<= 0.0 (double forget) 1.0))
    (bad! "forget must be in [0,1]" {:forget forget})))

(defn- schema-factored? [outcome-schema]
  (and (map? outcome-schema)
       (= :factored (:mode outcome-schema))))

(defn- outcome-spec [{:keys [outcomes outcome-schema modalities]}]
  (cond
    (or modalities (schema-factored? outcome-schema))
    (do
      (when (and outcome-schema outcomes)
        (bad! "factored model cannot combine :outcomes with outcome schema"
              {:outcomes outcomes :outcome-schema outcome-schema}))
      (let [raw (or modalities (:modalities outcome-schema))]
        {:mode :factored :modalities (normalize-modalities raw)}))
    :else
    (do
      (when (and outcome-schema outcomes
                 (not= (long outcomes) (long (:size outcome-schema))))
        (bad! "outcomes disagrees with outcome-schema size"
              {:outcomes outcomes :schema-size (:size outcome-schema)}))
      (let [sz (some-> outcome-schema :size)]
        {:mode :flat
         :outcomes (long (or outcomes
                             (when (and (integer? sz) (pos? (long sz))) sz)
                             1))}))))

(defn- construction-scalars [{:keys [max-degree prior forget] :as opts
                              :or {max-degree 8 prior 1.0 forget 0.99}}]
  (let [spec (outcome-spec opts)]
    (when (= :flat (:mode spec))
      (check-construction-ints (:outcomes spec) max-degree))
    (when (and (integer? max-degree) (not (pos? (long max-degree))))
      (bad! "max-degree must be a positive integer" {:max-degree max-degree}))
    (check-construction-ranges prior forget)
    (assoc spec
           :max-degree (long max-degree)
           :prior (double prior)
           :forget (double forget))))

(defn validate-construction [opts]
  (let [{:keys [states state-universe duration-prior]} opts
        spec (construction-scalars opts)
        base {:schema-version schema-version
              :max-degree (:max-degree spec)
              :prior (:prior spec)
              :forget (:forget spec)
              :state-universe (parse-universe states state-universe)
              :duration-prior (normalize-duration-prior duration-prior)}]
    (if (= :factored (:mode spec))
      (assoc base :mode :factored :modalities (:modalities spec))
      (assoc base :outcomes (:outcomes spec)))))
