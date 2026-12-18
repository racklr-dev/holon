(ns holon.lattice.eval
  "Backtest scoring for holon lattice forecasts under the reference
  evaluation contract: rows per node/channel with persistence/climatology benchmarks, peak-rate
  strata, escalation probability and Brier/AUC/AP/top-k scores, CRPS,
  coverage and PIT, history/climatology updates, and aggregation across
  periods. Forecast samples are period totals per simulation (from
  holon.lattice.model/forecast with :samples? true), widened by the learned
  period spread (see holon.lattice.calibrate) before scoring."
  (:require [augur.calibrate :as pcal]
            [augur.math :as m]
            [augur.score :as sc]
            [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.lattice.calibrate :as cal]
            [holon.lattice.model :as lat]))

(def channels
  "Channel names by index (reference ontology order). Forecasts may override
  with :channels."
  [:verbal-coop :material-coop :verbal-conflict :protest :coercion :violence])

(def channel-index (zipmap channels (range)))

(def escalation-ratio 1.5)

(def escalation-floor
  "An escalation must add at least this much per bin of the horizon, so noise
  in tiny counts does not count."
  0.04)

(def escalation-channels [:violence :protest :coercion :verbal-conflict])

(def history-length
  "Periods of history kept per node for the strata and benchmarks."
  6)

(def quiet-rate
  "Below this peak rate per bin over its history a node is quiet."
  0.1)

(def active-rate
  "From this peak rate per bin a node is active."
  1.0)

(def strata [:quiet :low :active])

(def top-k 10)

(def scored-kinds
  "The kinds of node whose escalations are pooled and reported."
  #{:actor :province :country :subregion})

(def kind-order [:dyad :pair :rest :actor :province :country :subregion :region :world])

(defn escalated? [a b horizon]
  (and (>= (double a) (* escalation-ratio (double b)))
       (>= (- (double a) (double b)) (* escalation-floor (double horizon)))))

(defn escalation-p
  "P(escalation) from a forecast sample `xs` of the total, the last total `b`
  and the horizon: the log-normal tail of the sample above the bar."
  ^double [^doubles xs b horizon]
  (let [n (alength xs)
        bar (Math/log1p (max (* escalation-ratio (double b))
                             (+ (double b) (* escalation-floor (double horizon)))))
        mu (loop [i 0 s 0.0]
             (if (< i n)
               (recur (inc i) (+ s (Math/log1p (aget xs i))))
               (/ s (double n))))
        sd (Math/sqrt (loop [i 0 s 0.0]
                        (if (< i n)
                          (let [d (- (Math/log1p (aget xs i)) mu)]
                            (recur (inc i) (+ s (* d d))))
                          (/ s (double n)))))]
    (if (< sd 1e-9)
      (if (>= mu bar) 1.0 0.0)
      (- 1.0 (m/normal-cdf (/ (- bar mu) sd))))))

(defn stratum [peak horizon]
  (let [r (/ (double peak) (double horizon))]
    (cond (< r quiet-rate) :quiet
          (< r active-rate) :low
          :else :active)))

;; --- benchmarks --------------------------------------------------------------------------

(defn climate-rate
  "The rate of escalation seen in `level`, `channel` and `stratum` over the
  periods scored so far, starting from 0.1."
  [clim level channel st]
  (let [[pos n] (get clim [level channel st] [0.0 0.0])]
    (/ (+ (double pos) 0.1) (+ (double n) 1.0))))

(defn learn-climate
  "`clim` updated with a period's scored rows."
  [clim scored]
  (reduce (fn [clim {:keys [level channel stratum escalated]}]
            (let [[pos n] (get clim [level channel stratum] [0.0 0.0])]
              (assoc clim [level channel stratum]
                     [(+ (double pos) (if escalated 1.0 0.0))
                      (+ (double n) 1.0)])))
          clim scored))

(defn history-rate
  "How often `series` (oldest first) escalated from one period to the next,
  with two pseudo-periods at `prior`."
  [series horizon prior]
  (let [k (count (filter true? (map (fn [b a] (escalated? a b horizon)) series (rest series))))]
    (/ (+ k (* 2.0 (double prior))) (+ (dec (count series)) 2.0))))

(def ^:private dcls (Class/forName "[D"))

(defn chan-val ^double [v ^long c]
  (cond (nil? v) 0.0
        (instance? dcls v) (aget ^doubles v c)
        :else (double (nth v c 0.0))))

(defn chan-val-vec ^double [v ^long c]
  (chan-val v c))

(defn add-history
  "`hist` with a period's `actual` totals appended for every node in either,
  zeros for a node with no events, keeping the last `history-length`. Optional
  C defaults to 6."
  ([hist actual] (add-history hist actual 6))
  ([hist actual C]
   (let [zero (double-array C)]
     (reduce (fn [h id]
               (let [v (conj (get h id []) (get actual id zero))]
                 (assoc h id (if (> (count v) history-length) (subvec v 1) v))))
             hist (distinct (concat (keys hist) (keys actual)))))))

;; --- prepared forecast and rows ----------------------------------------------------------

(defn prepare-forecast
  "Wrap a holon lattice forecast map (from lat/forecast with :samples? true)
  plus model context for scoring:
    {:period p :horizon h :sims S :ids [..] :samples {id [C arrays]}
     :kinds {id kind} :calibration cal :spread spread :spread-mode mode
     :channels channels}.
  Options override values from `model` (:calibration, :spread,
  [:config :spread-mode], node :kind)."
  [model fc {:keys [period horizon sims ids calibration spread spread-mode channels kinds]
             :or {channels channels}}]
  (let [ids (or ids (vec (keys fc)))
        kinds (or kinds
                  (into {} (for [id ids]
                             [id (let [i (get-in model [:index id])
                                       node (when (some? i) (nth (:nodes model) i))]
                                   (or (:kind node)
                                       (when-let [kf (get-in model [:config :kind-fn])]
                                         (kf id))
                                       :default))])))
        samples (into {} (for [id ids]
                           (let [sm (get-in fc [id :samples])]
                             (when-not sm
                               (throw (ex-info "eval forecast requires :samples? true"
                                               {:id id})))
                             [id (if (instance? clojure.lang.PersistentVector sm)
                                   (vec (map #(if (instance? dcls %) % (double-array %)) sm))
                                   (vec sm))])))
        first-c (some-> (first (vals samples)) first alength)
        sims (or sims first-c)]
    (when-not sims
      (throw (ex-info "eval forecast has no simulations" {:ids ids})))
    {:period period
     :horizon horizon
     :sims (long sims)
     :ids (vec ids)
     :samples samples
     :kinds kinds
     :channels (vec channels)
     :calibration (or calibration {})
     :spread (or spread {})
     :spread-mode (or spread-mode :coverage)}))

(defn- log-sorted [xs]
  (let [arr (double-array (map #(Math/log1p (max 0.0 (double %))) xs))]
    (java.util.Arrays/sort arr)
    arr))

(defn- mean [xs] (when (seq xs) (/ (reduce + (map double xs)) (double (count xs)))))

(defn rows
  "One row per forecast node with a history, and channel: what was forecast,
  what happened, and what the persistence/climatology/history benchmarks
  said. `ctx` is {:actual :hist :clim}."
  [fc {:keys [actual hist clim]}]
  (let [h (:horizon fc)
        chs (:channels fc)
        C (count chs)]
    (vec
     (for [id (:ids fc)
           :let [past (get hist id)]
           :when (seq past)
           :let [level (get (:kinds fc) id :default)
                 act (get actual id)
                 samples (get (:samples fc) id)]
           c (range C)
           :let [ch (nth chs c)
                 series (mapv #(chan-val % c) past)
                 b (peek series)
                 st (stratum (reduce max series) h)
                 raw (let [a (double-array (map #(double (aget ^doubles (nth samples c) %))
                                                (range (alength ^doubles (nth samples c)))))]
                       (java.util.Arrays/sort a)
                       a)
                 xs (cal/widen-by (:spread-mode fc) (:spread fc) [level ch st] raw)
                 n (alength xs)
                 a (chan-val act c)
                 p (escalation-p xs b h)
                 pc (climate-rate clim level ch st)]]
       {:id id :level level :channel ch :stratum st
        :actual a :last b
        :clim3 (mean (take-last 3 series))
        :mean (mean (vec xs))
        :q10 (m/quantile xs 0.1) :q50 (m/quantile xs 0.5) :q90 (m/quantile xs 0.9)
        :crps (sc/crps-sample (log-sorted (vec xs)) (Math/log1p a))
        :pit (let [ys (aclone xs)] (java.util.Arrays/sort ys) (sc/pit-bounds ys a))
        :crps-hist (sc/crps-sample (log-sorted series) (Math/log1p a))
        :p-escalate p
        :sims (long (:sims fc))
        :p-cal (pcal/calibrate (:calibration fc) [ch st] p cal/probability)
        :p-clim pc
        :p-hist (history-rate series h pc)
        :escalated (escalated? a b h)}))))

(defn- log-err [x a] (Math/abs (- (Math/log1p (max 0.0 (double x))) (Math/log1p (double a)))))

(defn total-scores [rs]
  {:n (count rs)
   :err-model (mean (map #(log-err (:mean %) (:actual %)) rs))
   :err-median (mean (map #(log-err (:q50 %) (:actual %)) rs))
   :err-persist (mean (map #(log-err (:last %) (:actual %)) rs))
   :err-clim (mean (map #(log-err (:clim3 %) (:actual %)) rs))
   :crps-model (mean (map :crps rs))
   :crps-hist (mean (map :crps-hist rs))
   :coverage80 (mean (map #(if (<= (double (:q10 %)) (double (:actual %)) (double (:q90 %))) 1.0 0.0) rs))
   :pit (let [bs (keep :pit rs)] (when (seq bs) (vec (sc/pit-histogram bs 10))))})

(defn escalation-row? [r]
  (some #{(:channel r)} escalation-channels))

(defn outcomes
  "Resolved escalation forecasts for augur.calibrate/learn, keyed by channel
  and stratum."
  [rs]
  (for [r rs
        :when (and (not (#{:region :world} (:level r))) (escalation-row? r))]
    {:key [(:channel r) (:stratum r)] :p (:p-escalate r) :outcome (:escalated r)}))

(defn score
  "Scores forecast `fc` in context `ctx` ({:actual :hist :clim}). Returns
  :period :rows :outcomes :scored (scored-kinds escalation rows) and :totals
  (sorted map [level channel] -> total-scores)."
  [fc ctx]
  (let [rs (rows fc ctx)
        period (:period fc)]
    {:period period
     :rows rs
     :outcomes (vec (outcomes rs))
     :scored (vec (for [r rs
                        :when (and (scored-kinds (:level r)) (escalation-row? r))]
                    (-> (select-keys r [:id :level :channel :stratum :last :actual
                                        :p-escalate :sims :p-cal :p-hist :p-clim
                                        :escalated])
                        (assoc :period period))))
     :totals (into (sorted-map)
                   (for [[k g] (group-by (juxt :level :channel) rs)]
                     [k (total-scores g)]))}))

;; --- scored rows on disk -----------------------------------------------------------------

(defn open-scored ^java.io.Writer [path]
  (doto ^java.io.Writer (io/writer path)
    (.write "[\n")))

(defn write-scored! [^java.io.Writer w rows]
  (doseq [r rows] (.write w (pr-str r)) (.write w "\n"))
  (.flush w))

(defn close-scored! [^java.io.Writer w]
  (.write w "]\n")
  (.close w))

(defn read-scored
  "The rows of a scored file, or only those of `level` and `channel`."
  ([path] (read-scored path nil nil))
  ([path level channel]
   (let [want (fn [line]
                (and (str/starts-with? line "{")
                     (or (nil? level) (str/includes? line (str ":level " level)))
                     (or (nil? channel) (str/includes? line (str ":channel " channel)))))]
     (with-open [r (io/reader path)]
       (into [] (comp (filter want)
                      (map edn/read-string)
                      (filter #(and (or (nil? level) (= level (:level %)))
                                    (or (nil? channel) (= channel (:channel %))))))
             (line-seq r))))))

;; --- pooled escalation scores ------------------------------------------------------------

(defn- brier [ps ys]
  (mean (map (fn [p y] (let [d (- (double p) (if y 1.0 0.0))] (* d d))) ps ys)))

(defn- top
  "Precision and recall among the `k` rows with the highest `f` per period."
  [g f k]
  (let [periods (vals (group-by :period g))
        hits (reduce + (for [rs periods]
                         (count (filter :escalated (take k (sort-by (comp - f) rs))))))
        slots (reduce + (for [rs periods] (min k (count rs))))
        pos (count (filter :escalated g))]
    {:precision (when (pos? slots) (/ hits (double slots)))
     :recall (when (pos? pos) (/ hits (double pos)))}))

(defn escalation-scores
  "Scores of the escalation rows `g`, pooled."
  [g]
  (let [ys (mapv :escalated g)]
    {:n (count g)
     :positives (count (filter true? ys))
     :rate (mean (map #(if % 1.0 0.0) ys))
     :brier-model (brier (map :p-escalate g) ys)
     :brier-cal (brier (map :p-cal g) ys)
     :brier-hist (brier (map :p-hist g) ys)
     :brier-clim (brier (map :p-clim g) ys)
     :auc-model (sc/auc (map :p-escalate g) ys)
     :auc-hist (sc/auc (map :p-hist g) ys)
     :ap-model (sc/avg-precision (map :p-escalate g) ys)
     :ap-hist (sc/avg-precision (map :p-hist g) ys)
     :top-model (top g :p-escalate top-k)
     :top-hist (top g :p-hist top-k)
     :mc-se (mean (for [r g :when (:sims r)]
                    (Math/sqrt (/ (* (double (:p-escalate r))
                                     (- 1.0 (double (:p-escalate r))))
                                  (double (:sims r))))))
     :brier-mc (mean (for [r g :when (:sims r)]
                       (/ (* (double (:p-escalate r))
                             (- 1.0 (double (:p-escalate r))))
                          (double (:sims r)))))}))

(defn- pooled-escalation
  "Escalation scores of `scored` rows, pooled by level, channel and stratum,
  and over :all strata."
  [scored]
  (let [groups (concat (group-by (juxt :level :channel :stratum) scored)
                       (group-by (juxt :level :channel (constantly :all)) scored))]
    (into {} (for [[k g] groups] [k (escalation-scores g)]))))

(defn- pooled-totals [results]
  (into (sorted-map)
        (for [key (distinct (mapcat (comp keys :totals) results))
              :let [xs (keep #(get-in % [:totals key]) results)]]
          [key (merge (into {} (for [f [:n :err-model :err-median :err-persist :err-clim
                                       :crps-model :crps-hist :coverage80]
                                    :let [vs (keep f xs)]
                                    :when (seq vs)]
                                [f (mean vs)]))
                      (let [ps (keep :pit xs)]
                        (when (seq ps) {:pit (apply mapv (fn [& v] (mean v)) ps)})))])))

(defn aggregate
  "Scores over several periods' results: totals averaged over periods,
  escalation pooled by level, channel and stratum (and :all strata)."
  ([results]
   {:periods (mapv :period results)
    :totals (pooled-totals results)
    :escalation (pooled-escalation (mapcat :scored results))})
  ([results scored-path]
   {:periods (mapv :period results)
    :totals (pooled-totals results)
    :escalation (into {}
                      (for [l (sort-by #(.indexOf ^java.util.List kind-order %) scored-kinds)
                            ch escalation-channels]
                        [(keyword (str l) (str ch))
                         (pooled-escalation (read-scored scored-path l ch))]))}))

(defn slim
  "A scored result without its rows, for keeping over a whole run."
  [r]
  (dissoc r :rows :scored :outcomes))
