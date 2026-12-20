(ns holon.agent.skill
  "Short-term outcomes for sparse cues and discrete actions. One learner per
  outcome of interest. Opt-in, domain-generic, EDN-safe persistent state:
  callers supply sparse cue IDs, action indices and outcome signals. Training
  returns an updated learner (pure); prediction and snapshots are read-only.
  See docs/SHORT-TERM-SKILLS.md."
  (:require [holon.rng :as rng]))

(def schema-version 1)

(defn- finite? [x]
  (and (number? x)
       (let [d (double x)] (and (= d d) (< (Math/abs d) Double/POSITIVE_INFINITY)))))

(defn- valid-positive-ints? [xs] (every? #(and (integer? %) (pos? (long %))) xs))
(defn- valid-memory? [m] (or (nil? m) (and (integer? m) (pos? (long m)))))

(defn- valid-params? [{:keys [width actions mode horizon memory prior minimum]}]
  (and (valid-positive-ints? [width actions horizon minimum])
       (#{:event :lags} mode) (>= (long actions) 2)
       (finite? prior) (>= (double prior) 0.0) (valid-memory? memory)))

(defn- validate-skill! [{:keys [delay lags]}]
  (when-not (or (nil? delay) (and (integer? delay) (<= 0 (long delay) (dec (long lags)))))
    (throw (ex-info "Invalid skill delay" {:delay delay :lags lags}))))

(defn make-skill
  "Create an EDN-safe short-term skill table for integer cues in [0,width)
  and actions in [0,actions). Options: :mode :event/:lags, :horizon, :memory,
  :prior, :minimum, :delay."
  [width actions opts]
  (let [opts (merge {:mode :event :horizon 8 :prior 0.0 :minimum 1} opts)
        lags (if (= :event (:mode opts)) 1 (long (:horizon opts)))
        cfg (assoc opts :width width :actions actions :lags lags
                   :n (* (long width) (long actions) lags))]
    (when-not (valid-params? cfg)
      (throw (ex-info "Invalid skill parameters"
                      {:width width :actions actions :mode (:mode cfg)})))
    (validate-skill! cfg)
    (cond-> {:schema-version schema-version :kind :short-term-skill
             :width (long width) :actions (long actions) :mode (:mode cfg)
             :horizon (long (:horizon cfg)) :lags lags :memory (:memory cfg)
             :prior (double (:prior cfg)) :minimum (long (:minimum cfg))
             :counts (vec (repeat (long (:n cfg)) 0))
             :means (vec (repeat (long (:n cfg)) 0.0))
             :pending []}
      (some? (:delay cfg)) (assoc :delay (long (:delay cfg))))))

(defn- inputs [skill cues]
  (let [bits (vec (distinct (vec cues)))]
    (when-not (every? #(and (integer? %) (<= 0 (long %)) (< (long %) (:width skill))) bits)
      (throw (ex-info "Cue outside skill table" {:cues bits})))
    bits))

(defn- add-row [counts means {:keys [actions lags memory bit action lag value]}]
  (let [i (+ (* (+ (* (long bit) (long actions)) (long action)) (long lags)) (long lag))
        n (inc (long (nth counts i)))
        m (double (nth means i))
        denom (long (if memory (min n (long memory)) n))
        nv (+ m (/ (- (double value) m) (double denom)))]
    [(assoc counts i n) (assoc means i nv)]))

(defn- add! [skill [bits action lag value]]
  (let [{:keys [actions lags memory counts means]} skill
        row {:actions actions :lags lags :memory memory
             :action action :lag lag :value value}]
    (reduce (fn [[cs ms] bit]
              (add-row cs ms (assoc row :bit bit)))
            [counts means] bits)))

(defn- event-window [skill recent]
  (let [[bits move] (first recent)
        [counts means] (add! skill [bits move 0 (if (some #(pos? (double (nth % 2))) recent) 1.0 0.0)])]
    (assoc skill :counts counts :means means)))

(defn end-episode!
  "Flush pending event-mode windows at an episode boundary (each remaining
  pending step gets a truncated window whose signal is any positive signal in
  its remaining suffix), then clear :pending. In :lags mode there are no
  future outcomes to attribute, so pending is simply cleared."
  [skill]
  (if (and (= :event (:mode skill)) (seq (:pending skill)))
    (let [pending (vec (:pending skill))
          n (count pending)
          skill' (reduce
                  (fn [sk i]
                    (let [window (subvec pending i)
                          [bits move] (first window)
                          sig (if (some #(pos? (double (nth % 2))) window)
                                1.0 0.0)
                          [counts means] (add! sk [bits move 0 sig])]
                      (assoc sk :counts counts :means means)))
                  skill (range n))]
      (assoc skill' :pending []))
    (assoc skill :pending [])))

(defn observe!
  "Pure observe: call once per decision with cues before the move, actual
  action and immediate signal (0 for silence). Empty cues still advance time.
  Returns updated skill; call end-episode! after terminal step."
  [skill cues action signal]
  (let [{:keys [mode horizon actions pending]} skill]
    (when-not (and (integer? action) (<= 0 (long action)) (< (long action) (long actions))
                   (finite? signal))
      (throw (ex-info "Invalid move or signal" {:action action :signal signal})))
    (let [recent (conj (vec pending) [(inputs skill cues) (long action) (double signal)])
          n (count recent)]
      (if (= mode :event)
        (let [skill (cond-> skill (= n (long horizon)) (event-window recent))]
          (assoc skill :pending (if (= n (long horizon)) (into [] (rest recent)) recent)))
        (let [skill (reduce (fn [sk lag]
                              (let [[bits move] (nth recent (- n lag 1))
                                    [counts means] (add! sk [bits move lag (double signal)])]
                                (assoc sk :counts counts :means means)))
                            skill (range n))]
          (assoc skill :pending (vec (take-last (dec (long horizon)) recent))))))))

(defn- cue-eligible? [skill counts offset]
  (let [{:keys [actions lags minimum]} skill]
    (every? #(>= (long (nth counts (+ offset (* (long %) lags)))) (long minimum))
            (range actions))))

(defn- accumulate-cue [skill sums offset]
  (let [{:keys [actions lags prior counts means]} skill]
    (reduce (fn [s a]
              (let [idx (+ offset (* (long a) lags))
                    n (double (nth counts idx))
                    est (* (double (nth means idx)) (/ n (+ n (double prior))))]
                (assoc s a (+ (double (nth s a)) est))))
            sums (range actions))))

(defn- best-estimate [best est]
  (if (and est (or (nil? best) (> (double (:spread est)) (double (:spread best))))) est best))

(defn- lag-estimates [skill bits lag]
  (let [actions (long (:actions skill)) lags (long (:lags skill)) counts (:counts skill)
        [used sums] (reduce (fn [[used sums] bit]
                              (let [offset (+ (* (long bit) actions lags) lag)]
                                (if (cue-eligible? skill counts offset)
                                  [(inc used) (accumulate-cue skill sums offset)]
                                  [used sums])))
                            [0 (vec (repeat actions 0.0))] bits)]
    (when (pos? used)
      (let [scores (mapv #(/ (double (nth sums %)) (double used)) (range actions))]
        {:lag lag :scores scores :spread (- (apply max scores) (apply min scores))}))))

(defn- best-lag-estimate [skill bits lo hi]
  (loop [lag lo best nil]
    (if (>= lag hi) best (recur (inc lag) (best-estimate best (lag-estimates skill bits lag))))))

(defn predict [skill cues]
  (let [bits (inputs skill cues) lags (long (:lags skill)) delay (:delay skill)
        lo (if (nil? delay) 0 (long delay)) hi (if (nil? delay) lags (inc lo))]
    (when (< lo hi) (best-lag-estimate skill bits lo hi))))

(defn calibrate [skill]
  (let [{:keys [actions width counts lags mode]} skill]
    (when-not (= mode :lags)
      (throw (ex-info "Delay calibration requires signed outcomes" {})))
    (let [evidence (mapv (fn [lag]
                           (let [probe (assoc skill :delay lag)]
                             (reduce + 0.0
                                     (for [bit (range width)
                                           :let [spread (:spread (predict probe [bit]))]
                                           :when spread]
                                       (let [base (+ lag (* bit actions lags))
                                             n (apply min (for [a (range actions)]
                                                            (long (nth counts (+ base (* a lags))))))]
                                         (* n spread spread))))))
                         (range lags))
          peak (apply max evidence)
          cutoff (* 0.5 peak)]
      (assoc skill :delay (long (or (first (keep-indexed #(when (>= %2 cutoff) %1) evidence)) 0))))))

(defn recommend [skill cues]
  (let [{:keys [spread scores]} (predict skill cues)]
    (when (and spread (pos? (double spread)))
      (first (keep-indexed #(when (= %2 (apply max scores)) %1) scores)))))

(defn check-epsilon
  "Validate an exploration rate in [0,1] and return it as a double."
  [epsilon]
  (when-not (and (finite? epsilon) (<= 0.0 (double epsilon) 1.0))
    (throw (ex-info "Invalid exploration rate" {:epsilon epsilon})))
  (double epsilon))

(defn- distribution [scores epsilon]
  (let [epsilon (check-epsilon epsilon)
        actions (count scores) high (apply max scores)
        n (count (filter #(= % high) scores))]
    (mapv #(+ (/ (double epsilon) actions)
              (if (= high %) (/ (- 1.0 (double epsilon)) n) 0.0)) scores)))

(defn probabilities [{:keys [actions] :as skill} cues epsilon]
  (distribution (or (:scores (predict skill cues)) (vec (repeat (long actions) 0.0))) epsilon))

(defn arbitrate [weighted cues epsilon]
  (let [n (:actions (ffirst weighted))]
    (when-not (and n (every? (fn [[model weight]]
                               (and (= n (:actions model)) (finite? weight)
                                    (not (neg? (double weight)))))
                             weighted))
      (throw (ex-info "Expected compatible skills and nonnegative priorities" {})))
    (distribution
     (reduce (fn [scores [model weight]]
               (if-let [values (:scores (predict model cues))]
                 (mapv #(+ %1 (* (double weight) %2)) scores values)
                 scores))
             (vec (repeat (long n) 0.0)) weighted) epsilon)))

(defn sample [probs random]
  (let [u (rng/next-double! random)]
    (loop [i 0 acc 0.0]
      (let [v (+ acc (double (nth probs i)))]
        (if (or (< u v) (= i (dec (count probs)))) i (recur (inc i) v))))))

(defn snapshot
  "The skill state is already an independent EDN-safe value; return a deep
  plain copy with vectors (no atoms/primitive arrays)."
  [skill]
  {:schema-version schema-version :kind :short-term-skill
   :width (long (:width skill)) :actions (long (:actions skill))
   :mode (:mode skill) :horizon (long (:horizon skill)) :lags (long (:lags skill))
   :memory (:memory skill) :prior (double (:prior skill)) :minimum (long (:minimum skill))
   :delay (:delay skill) :counts (vec (:counts skill)) :means (vec (:means skill))
   :pending (mapv (fn [[bits a sig]] [(mapv long bits) (long a) (double sig)])
                  (:pending skill))})

(defn- check-snapshot! [snap]
  (when-not (and (map? snap) (= schema-version (:schema-version snap))
                 (= :short-term-skill (:kind snap)))
    (throw (ex-info "Invalid skill snapshot" {:snapshot snap}))))

(defn- check-tables! [snap n]
  (let [counts (:counts snap) means (:means snap)]
    (when-not (and (sequential? counts) (= n (count counts))
                   (every? #(and (integer? %) (<= 0 (long %))) counts)
                   (sequential? means) (= n (count means))
                   (every? finite? means))
      (throw (ex-info "Invalid skill snapshot tables"
                      {:expected n :counts (count counts) :means (count means)})))))

(defn- valid-pending-row? [row]
  (and (sequential? row) (= 3 (count row))
       (sequential? (first row)) (every? integer? (first row))
       (integer? (second row)) (finite? (nth row 2))))

(defn- check-pending! [pts]
  (when-not (and (sequential? pts) (every? valid-pending-row? pts))
    (throw (ex-info "Invalid skill snapshot pending windows" {}))))

(defn restore [snap]
  (check-snapshot! snap)
  (let [skill (make-skill (:width snap) (:actions snap)
                          (select-keys snap [:mode :horizon :memory :prior :minimum :delay]))
        n (* (long (:width skill)) (long (:actions skill)) (long (:lags skill)))]
    (check-tables! snap n)
    (check-pending! (:pending snap))
    (assoc skill :counts (mapv long (:counts snap))
           :means (mapv double (:means snap))
           :pending (mapv (fn [[bits a sig]] [(mapv long bits) (long a) (double sig)])
                          (:pending snap)))))
