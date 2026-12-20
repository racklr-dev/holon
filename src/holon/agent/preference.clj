(ns holon.agent.preference
  "Expected utility and epistemic value (state information gain) of a
  predicted observation distribution under a preference. Expected utility
  and the mutual-information form of information gain follow pymdp
  legacy/control.py (calc_expected_utility, calc_states_info_gain, MIT)."
)

(set! *unchecked-math* true)

(defn log-softmax
  "Numerically stable log softmax of log-preference scores."
  ^doubles [scores]
  (let [n (count scores)
        mx (double (apply max (map double scores)))
        lse (Math/log (reduce + 0.0
                               (for [s scores]
                                 (Math/exp (- (double s) mx)))))]
    (double-array (for [s scores] (- (double s) mx lse)))))

(defn expected-utility
  "Expected utility sum_o q[o] * log softmax(C)[o] for one predicted
  observation distribution `q` and log-preference vector `c`."
  ^double [q c]
  (let [q (vec q)
        lp (log-softmax c)]
    (when (not= (count q) (alength lp))
      (throw (ex-info "prediction and preference lengths differ"
                      {:prediction (count q) :preference (alength lp)})))
    (loop [i 0 acc 0.0]
      (if (< i (count q))
        (recur (inc i) (+ acc (* (double (nth q i)) (aget lp i))))
        acc))))

(defn expected-utility-over-time
  "Sum of expected utility over predicted-observation vectors `qos`.
  `c` is either one log-preference vector reused for every step or a
  matching sequence of log-preference vectors."
  ^double [qos c]
  (let [qos (vec qos)
        n (count qos)
        cs (if (and (seq c) (number? (first c)))
             (repeat n c)
             c)
        cs (vec cs)]
    (when (not= n (count cs))
      (throw (ex-info "preference-step count differs from prediction count"
                      {:predictions n :preferences (count cs)})))
    (reduce + 0.0 (map expected-utility qos cs))))

(defn entropy
  "Shannon entropy (nats) of a probability vector; zero terms skipped."
  ^double [p]
  (loop [i 0 acc 0.0]
    (if (< i (count p))
      (let [x (double (nth p i))]
        (recur (inc i) (if (> x 0.0) (- acc (* x (Math/log x))) acc)))
      acc)))

(defn- check-info-gain-shapes! [rows qs]
  (let [ns (count qs)
        no (count (first rows))]
    (when (or (not= ns (count rows)) (zero? ns))
      (throw (ex-info "likelihood and state belief shapes differ"
                      {:rows (count rows) :states ns})))
    (doseq [row rows]
      (when (not= no (count row))
        (throw (ex-info "likelihood row lengths differ"
                        {:expected no :actual (count row)}))))
    no))

(defn- outcome-mixture [rows qs no]
  (let [qo (double-array no)
        ns (count qs)]
    (dotimes [s ns]
      (let [ps (double (nth qs s))
            row (nth rows s)]
        (when (pos? ps)
          (dotimes [o no]
            (aset qo o (+ (aget qo o) (* ps (double (nth row o)))))))))
    (vec qo)))

(defn- conditional-entropy [rows qs]
  (loop [s 0 acc 0.0]
    (if (< s (count qs))
      (let [ps (double (nth qs s))]
        (recur (inc s)
               (if (pos? ps)
                 (+ acc (* ps (entropy (nth rows s))))
                 acc)))
      acc)))

(defn info-gain
  "Expected information gain in nats about hidden states `qs` from
  likelihood rows (zero for certain/uninformative beliefs)."
  ^double [likelihood qs]
  (let [rows (vec likelihood)
        qs (vec qs)
        no (check-info-gain-shapes! rows qs)
        ho (entropy (outcome-mixture rows qs no))
        hcond (conditional-entropy rows qs)
        mi (- ho hcond)]
    (if (< mi 0.0) 0.0 mi)))

(defn drive->log-preference
  "Map of need id -> -drive, the preference view of a drive map."
  [drives]
  (into {} (for [[id d] drives] [id (- (double d))])))
