(ns holon.region.decision
  "C0 generic inert decision-head state container only. No learning, EFE, EVC,
  or proposal logic (deferred to C1)."
  (:require [holon.region.schema :as schema]))

(defn- head-confidence
  "Frozen inert confidence formula: margin * visits/(visits+1), where
  margin = |v0-v1|/(1+|v0-v1|)."
  [option-values visits]
  (let [v0 (double (nth option-values 0 0.0))
        v1 (double (nth option-values 1 0.0))
        margin (Math/abs (- v0 v1))
        m (/ margin (+ 1.0 margin))
        visits (long visits)]
    (* m (/ (double visits) (+ 1.0 (double visits))))))

(defn make-head
  ([] (make-head {}))
  ([{:keys [option-values visits confidence schema last-event]
     :or {option-values [0.0 0.0] visits 0}}]
   (let [sch (or schema schema/decision-schema)
         conf (if (some? confidence) (double confidence)
                  (head-confidence option-values visits))]
     {:schema-version schema/schema-version
      :schema sch
      :schema-hash (schema/digest sch)
      :option-values (mapv double option-values)
      :visits (long visits)
      :confidence (double conf)
      :last-event (or last-event 0)
      :archived? false})))

(defn inert-advance
  "Frozen C0 inert bookkeeping update: visits++, confidence from stored option
  values and visits, last-event; option values unchanged."
  [head t]
  (let [ov (:option-values head)
        v0 (double (nth ov 0 0.0))
        v1 (double (nth ov 1 0.0))
        margin (Math/abs (- v0 v1))
        m (/ margin (+ 1.0 margin))
        visits (inc (long (:visits head 0)))
        conf (* m (/ (double visits) (+ 1.0 (double visits))))
        t (long t)]
    (if (= 8 (count head))
      {:schema-version (:schema-version head)
       :schema (:schema head)
       :schema-hash (:schema-hash head)
       :option-values (:option-values head)
       :visits visits
       :confidence conf
       :last-event t
       :archived? (:archived? head)}
      (assoc head :visits visits :confidence conf :last-event t))))

(defn compatible? [a b]
  (and (= (schema/digest (:schema a)) (schema/digest (:schema b)))
       (schema/full-equal? (:schema a) (:schema b))))

(defn combine-heads
  "Merge two compatible heads by effective-visit-weighted average of option
  values and confidence; visits sum. Returns [head' status]."
  [a b]
  (if-not (compatible? a b)
    [nil :incompatible]
    (let [na (double (:visits a 0)) nb (double (:visits b 0))
          n (+ na nb)]
      [(if (zero? n)
         a
         (let [v (mapv (fn [x y] (/ (+ (* na (double x)) (* nb (double y))) n))
                       (:option-values a) (:option-values b))
               conf (/ (+ (* na (double (:confidence a 0.0)))
                          (* nb (double (:confidence b 0.0)))) n)]
           (assoc a :option-values v :confidence conf :visits (long n))))
       :combined])))

(defn archive-head [head] (assoc head :archived? true))
(defn checkpoint-value [head] head)
