(ns holon.quality
  "Opt-in jolt-metrics quality runner/gate for Holon.

  Commands (normally through deps.edn tasks):
    jolt quality          static gate against quality/metrics-baseline.edn
    jolt metrics-report   full reports to target/metrics (git+abstractions)
    jolt metrics-baseline explicit baseline refresh (never run by the gate)
    jolt -M:quality selftest  synthetic gate/runner unit tests

  The gate and baseline use the deterministic static analysis profile
  (:git false :abstractions false) so queue scores do not drift with commit
  churn; metrics-report includes git history/churn and abstractions by default
  and accepts --fast (or --no-git / --no-abstractions). Baseline schema 2 also
  ratchets canonical duplicate function families (new family fails, fixed
  allowed; line/distance independent), and the gate runs the repository
  duplicate-top-level-def scanner (holon.source-hygiene)."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [metrics.baseline :as baseline]
            [metrics.config :as config]
            [metrics.core :as core]
            [metrics.git :as git]
            [metrics.html :as html]
            [metrics.json :as json]
            [metrics.report :as report]
            [holon.source-hygiene :as hygiene]))

(set! *unchecked-math* true)

(def tool-name "jolt-metrics")
(def tool-tag "v0.9.0")
(def tool-sha "115a84112afa2ad55a24dce0708383856fbe1061")
(def baseline-path "quality/metrics-baseline.edn")
(def report-dir "target/metrics")
(def analyze-dir ".")
(def static-profile {:git false :abstractions false})
(def full-profile {:git true :abstractions true})

(defn tool-info []
  {:name tool-name :tag tool-tag :sha tool-sha})

;; --- canonical EDN and SHA-256 ---------------------------------------------

(defn canonical-edn
  "Deterministic EDN text: maps sorted by pr-str key, sets sorted by pr-str."
  [x]
  (cond
    (nil? x) "nil"
    (boolean? x) (if x "true" "false")
    (number? x) (pr-str x)
    (string? x) (pr-str x)
    (keyword? x) (pr-str x)
    (symbol? x) (pr-str x)
    (char? x) (pr-str x)
    (vector? x) (str "[" (str/join " " (map canonical-edn x)) "]")
    (list? x) (str "(" (str/join " " (map canonical-edn x)) ")")
    (set? x) (str "#{" (str/join " " (sort (map canonical-edn x))) "}")
    (map? x)
    (str "{"
         (str/join ", "
                   (for [[k v] (sort-by (comp pr-str key) x)]
                     (str (canonical-edn k) " " (canonical-edn v))))
         "}")
    :else (pr-str x)))

(def ^:private k256
  [0x428a2f98 0x71374491 0xb5c0fbcf 0xe9b5dba5 0x3956c25b 0x59f111f1 0x923f82a4 0xab1c5ed5
   0xd807aa98 0x12835b01 0x243185be 0x550c7dc3 0x72be5d74 0x80deb1fe 0x9bdc06a7 0xc19bf174
   0xe49b69c1 0xefbe4786 0x0fc19dc6 0x240ca1cc 0x2de92c6f 0x4a7484aa 0x5cb0a9dc 0x76f988da
   0x983e5152 0xa831c66d 0xb00327c8 0xbf597fc7 0xc6e00bf3 0xd5a79147 0x06ca6351 0x14292967
   0x27b70a85 0x2e1b2138 0x4d2c6dfc 0x53380d13 0x650a7354 0x766a0abb 0x81c2c92e 0x92722c85
   0xa2bfe8a1 0xa81a664b 0xc24b8b70 0xc76c51a3 0xd192e819 0xd6990624 0xf40e3585 0x106aa070
   0x19a4c116 0x1e376c08 0x2748774c 0x34b0bcb5 0x391c0cb3 0x4ed8aa4a 0x5b9cca4f 0x682e6ff3
   0x748f82ee 0x78a5636f 0x84c87814 0x8cc70208 0x90befffa 0xa4506ceb 0xbef9a3f7 0xc67178f2])

(def ^:private h0 [0x6a09e667 0xbb67ae85 0x3c6ef372 0xa54ff53a
                   0x510e527f 0x9b05688c 0x1f83d9ab 0x5be0cd19])

(defn- u32 ^long [x] (bit-and (long x) 0xffffffff))

(defn- rotr ^long [^long x ^long n]
  (u32 (bit-or (unsigned-bit-shift-right x n)
               (bit-shift-left x (- 32 n)))))

(defn- utf8-bytes [s]
  (vec
   (mapcat
    (fn [ch]
      (let [cp (long (int ch))]
        (cond
          (< cp 0x80) [cp]
          (< cp 0x800) [(bit-or 0xc0 (bit-shift-right cp 6))
                        (bit-or 0x80 (bit-and cp 0x3f))]
          (< cp 0x10000) [(bit-or 0xe0 (bit-shift-right cp 12))
                          (bit-or 0x80 (bit-and (bit-shift-right cp 6) 0x3f))
                          (bit-or 0x80 (bit-and cp 0x3f))]
          :else [(bit-or 0xf0 (bit-shift-right cp 18))
                 (bit-or 0x80 (bit-and (bit-shift-right cp 12) 0x3f))
                 (bit-or 0x80 (bit-and (bit-shift-right cp 6) 0x3f))
                 (bit-or 0x80 (bit-and cp 0x3f))])))
    s)))

(defn- pad-bytes [bytes]
  (let [n (count bytes)
        bitlen (* 8 n)
        rem (mod (+ n 1) 64)
        zeros (mod (- 56 rem) 64)
        lenbytes (for [shift (range 56 -1 -8)]
                   (bit-and (bit-shift-right bitlen shift) 0xff))]
    (vec (concat bytes [0x80] (repeat zeros 0) lenbytes))))

(defn- parse-block [chunk]
  (vec (for [j (range 16)]
         (let [off (* 4 j)]
           (bit-or (bit-shift-left (nth chunk off) 24)
                   (bit-shift-left (nth chunk (+ off 1)) 16)
                   (bit-shift-left (nth chunk (+ off 2)) 8)
                   (nth chunk (+ off 3)))))))

(defn- extend-schedule [w0]
  (loop [i 16 ws w0]
    (if (< i 64)
      (let [x (nth ws (- i 15))
            y (nth ws (- i 2))
            s0 (bit-xor (rotr x 7) (rotr x 18) (unsigned-bit-shift-right x 3))
            s1 (bit-xor (rotr y 17) (rotr y 19) (unsigned-bit-shift-right y 10))
            v (u32 (+ (nth ws (- i 16)) s0 (nth ws (- i 7)) s1))]
        (recur (inc i) (conj ws v)))
      ws)))

(defn- compress [hs chunk]
  (let [w (extend-schedule (parse-block chunk))
        [a b c d e f g h]
        (loop [i 0
               a (nth hs 0) b (nth hs 1) c (nth hs 2) d (nth hs 3)
               e (nth hs 4) f (nth hs 5) g (nth hs 6) h (nth hs 7)]
          (if (< i 64)
            (let [s1 (bit-xor (rotr e 6) (rotr e 11) (rotr e 25))
                  ch (bit-xor (bit-and e f) (bit-and (u32 (bit-not e)) g))
                  t1 (u32 (+ h s1 ch (nth k256 i) (nth w i)))
                  s0 (bit-xor (rotr a 2) (rotr a 13) (rotr a 22))
                  maj (bit-xor (bit-and a b) (bit-and a c) (bit-and b c))
                  t2 (u32 (+ s0 maj))]
              (recur (inc i)
                     (u32 (+ t1 t2)) a b c
                     (u32 (+ d t1)) e f g))
            [a b c d e f g h]))]
    (mapv u32 (map + hs [a b c d e f g h]))))

(defn sha256
  "SHA-256 hex digest of the UTF-8 bytes of `s`."
  [s]
  (let [data (pad-bytes (utf8-bytes s))
        chunks (partition 64 data)
        hs (reduce compress h0 chunks)]
    (apply str (map #(format "%08x" (u32 %)) hs))))

(defn config-hash [cfg]
  (sha256 (canonical-edn cfg)))

;; --- duplicate function families -------------------------------------------

(defn- place-key [{:keys [path name]}]
  [(str path) (str name)])

(defn duplicate-family
  "Canonical line- and distance-independent duplicate family for a result
  :duplicates pair (or an already canonical family). Each endpoint is reduced
  to {:path .. :name ..}; endpoints are sorted so :a/:b order does not matter."
  [dup]
  (let [[a b] (if (and (map? dup) (contains? dup :a))
                [(:a dup) (:b dup)]
                dup)]
    (->> [a b]
         (map #(select-keys % [:path :name]))
         (sort-by place-key)
         vec)))

(defn- family-key [family]
  (mapv place-key family))

(defn canonical-duplicate-families
  "Sorted distinct canonical duplicate families from a result :duplicates
  vector or an already canonical baseline list."
  [duplicates]
  (->> duplicates
       (map duplicate-family)
       (reduce (fn [m f] (assoc m (family-key f) f)) {})
       (vals)
       (sort-by family-key)
       vec))

(defn duplicate-family-diff
  "Compare baseline duplicate families with current ones. Families match by
  sorted endpoint [{:path :name} {:path :name}]; line numbers and NCD
  distance are ignored. Fixed families are allowed; new families fail."
  [baseline-duplicates current-duplicates]
  (let [old (into {} (map (juxt family-key identity))
                  (canonical-duplicate-families baseline-duplicates))
        now (into {} (map (juxt family-key identity))
                  (canonical-duplicate-families current-duplicates))
        old-keys (set (keys old))
        now-keys (set (keys now))
        new-fams (->> (remove old-keys now-keys)
                      (sort-by pr-str)
                      (mapv now))
        fixed-fams (->> (remove now-keys old-keys)
                        (sort-by pr-str)
                        (mapv old))]
    {:new new-fams
     :fixed fixed-fams
     :unchanged (count (filter now-keys old-keys))}))

;; --- baseline and gate logic -----------------------------------------------

(defn normalize-entry [e]
  (select-keys e [:kind :path :name :score :metrics]))

(defn lint-multiset [lints]
  (if (map? lints)
    lints
    (reduce (fn [m {:keys [path rule level message]}]
              (update m [path rule level message] (fnil inc 0)))
            {}
            lints)))

(defn- lint-vector [lints]
  (->> (lint-multiset lints)
       (map (fn [[[path rule level message] n]]
              {:path path :rule rule :level level :message message :count n}))
       (sort-by (juxt :path (comp str :rule) (comp str :level) :message))
       vec))

(defn baseline-from-result
  "Compact deterministic baseline map from an analyze-dir result."
  ([result config-sha256] (baseline-from-result result config-sha256 {}))
  ([result config-sha256 {:keys [analyze-dir tool analysis-profile]
                          :or {analyze-dir analyze-dir
                               tool (tool-info)
                               analysis-profile static-profile}}]
   {:schema-version 2
    :tool tool
    :config-sha256 config-sha256
    :analyze-dir analyze-dir
    :analysis-profile analysis-profile
    :summary (:summary result)
    :queue (mapv normalize-entry (:queue result))
    :lints (lint-vector (:lints result))
    :duplicates (canonical-duplicate-families (:duplicates result))}))

(defn baseline-edn [baseline]
  (canonical-edn baseline))

(defn- baseline-lints-map [baseline-lints]
  (if (map? baseline-lints)
    baseline-lints
    (reduce (fn [m {:keys [path rule level message count]}]
              (assoc m [path rule level message] (long (or count 1))))
            {}
            baseline-lints)))

(defn lint-diff
  "Compare current lints (results vector or multiset) with baseline lints
  (baseline vector or multiset). Keys are line-shift-insensitive
  [path rule level message] counts."
  [baseline-lints current-lints]
  (let [old (baseline-lints-map baseline-lints)
        now (lint-multiset current-lints)
        ks (sort-by pr-str (distinct (concat (keys old) (keys now))))
        rows (for [k ks
                   :let [[path rule level message] k
                         before (long (get old k 0))
                         after (long (get now k 0))
                         delta (- after before)]
                   :when (not= before after)]
               {:path path :rule rule :level level :message message
                :before before :after after :delta delta})
        changed (vec rows)]
    {:new-or-worse (vec (filter #(and (contains? #{:warning :error} (:level %))
                                     (pos? (:delta %)))
                                changed))
     :new-info (vec (filter #(and (= :info (:level %)) (pos? (:delta %)))
                            changed))
     :fixed (vec (filter #(neg? (:delta %)) changed))
     :changed changed}))

(defn metadata-issues [baseline context]
  (let [expected-tool (or (:tool context) (tool-info))
        cfg (:config-sha256 context)
        dir (:analyze-dir context)
        profile (:analysis-profile context)]
    (cond-> []
      (not (map? baseline)) (conj "baseline is missing or not an EDN map")
      (and (map? baseline) (not= 2 (:schema-version baseline)))
      (conj (str "baseline schema-version mismatch: expected 2, got "
                 (pr-str (:schema-version baseline))
                 (when (= 1 (:schema-version baseline))
                   " (schema 1 lacks duplicate families; refresh with jolt metrics-baseline after review)")))
      (and (map? baseline) (not= tool-name (get-in baseline [:tool :name])))
      (conj (str "baseline tool name mismatch: " (pr-str (get-in baseline [:tool :name]))))
      (and (map? baseline) (not= (:tag expected-tool) (get-in baseline [:tool :tag])))
      (conj (str "baseline tool tag mismatch: expected " (:tag expected-tool)
                 ", got " (pr-str (get-in baseline [:tool :tag]))))
      (and (map? baseline) (not= (:sha expected-tool) (get-in baseline [:tool :sha])))
      (conj (str "baseline tool sha mismatch: expected " (:sha expected-tool)
                 ", got " (pr-str (get-in baseline [:tool :sha]))))
      (and (map? baseline) cfg (not= cfg (:config-sha256 baseline)))
      (conj (str "baseline config SHA-256 mismatch: expected " cfg
                 ", got " (pr-str (:config-sha256 baseline))))
      (and (map? baseline) dir (not= dir (:analyze-dir baseline)))
      (conj (str "baseline analyze-dir mismatch: expected " (pr-str dir)
                 ", got " (pr-str (:analyze-dir baseline))))
      (and (map? baseline) profile (:analysis-profile baseline)
           (not= profile (:analysis-profile baseline)))
      (conj (str "baseline analysis-profile mismatch: expected " (pr-str profile)
                 ", got " (pr-str (:analysis-profile baseline)))))))

(defn evaluate-gate
  "Pure gate evaluation over a baseline and a current analyze-dir result.
  context: {:config-sha256 .. :analyze-dir .. :tool .. :analysis-profile ..}.
  Result may carry :duplicate-defs (repo duplicate top-level definitions from
  holon.source-hygiene/repo-duplicates) and :duplicates (jolt-metrics pairs).
  Returns {:ok? .. :checks {:metadata :errors :queue :lints :duplicates
  :duplicate-defs} .. }."
  [baseline result context]
  (let [metadata (metadata-issues baseline context)
        errors (vec (:errors result))
        unreadable (long (or (get-in result [:summary :unreadable]) 0))
        files (set (map :path (:files result)))
        qdiff (if (map? baseline)
                (baseline/compare-queues (:queue baseline) (:queue result) files)
                {:fixed [] :improved [] :worse [] :new [] :unchanged 0 :not-analyzed []})
        ldiff (if (map? baseline)
                (lint-diff (:lints baseline) (:lints result))
                {:new-or-worse [] :new-info [] :fixed [] :changed []})
        ddiff (if (map? baseline)
                (duplicate-family-diff (:duplicates baseline) (:duplicates result))
                {:new [] :fixed [] :unchanged 0})
        duplicate-defs (vec (:duplicate-defs result))
        queue-ok? (and (empty? (:new qdiff)) (empty? (:worse qdiff)))
        lints-ok? (empty? (:new-or-worse ldiff))
        duplicates-ok? (empty? (:new ddiff))
        duplicate-defs-ok? (empty? duplicate-defs)
        errors-ok? (and (empty? errors) (zero? unreadable))
        metadata-ok? (empty? metadata)
        ok? (and metadata-ok? errors-ok? queue-ok? lints-ok?
                 duplicates-ok? duplicate-defs-ok?)]
    {:ok? (boolean ok?)
     :checks {:metadata (boolean metadata-ok?)
              :errors (boolean errors-ok?)
              :queue (boolean queue-ok?)
              :lints (boolean lints-ok?)
              :duplicates (boolean duplicates-ok?)
              :duplicate-defs (boolean duplicate-defs-ok?)}
     :metadata-issues metadata
     :errors errors
     :unreadable unreadable
     :queue-diff qdiff
     :lint-diff ldiff
     :duplicate-diff ddiff
     :duplicate-defs duplicate-defs}))

;; --- analysis, reports, commands -------------------------------------------

(defn- load-project-config []
  (config/load-config "." nil))

(defn- analyze
  "Run metrics.core/analyze-dir with project config and profile opts.
  profile keys: :git :abstractions :gitignore :days :commits."
  [cfg profile]
  (let [{:keys [git abstractions gitignore days commits]
         :or {git false abstractions false gitignore true days 90 commits 500}} profile
        ignored (when gitignore (git/ignored "."))
        base {:exclude (:exclude cfg)
              :ignored ignored
              :test-paths (:test-paths cfg)
              :api-namespaces (:api-namespaces cfg)
              :api-paths (:api-paths cfg)
              :thresholds (:thresholds cfg)
              :linters (:linters cfg)
              :abstractions abstractions}]
    (core/analyze-dir "." (cond-> base
                            git
                            (assoc :days days
                                   :changes (git/changes "." days)
                                   :history (git/history
                                             "." commits
                                             #(core/code-path? "." base %)))))))

(defn- pct [x] (if (number? x) (str (/ (Math/round (* 1000.0 (double x))) 1000.0)) "nil"))

(defn- summary-line [result]
  (let [s (:summary result)
        q (:queue result)]
    (str "files=" (:files s) " unreadable=" (:unreadable s)
         " lints=" (:lints s)
         " queue=" (count q)
         " critical=" (count (filter #(= :critical (:severity %)) q))
         " warning=" (count (filter #(= :warning (:severity %)) q))
         " maintainability-avg=" (pct (:avg-maintainability s))
         " duplicates=" (:duplicates s)
         " abstractions=" (pr-str (:abstractions s))
         " functions=" (:functions s)
         " loc=" (:loc s))))

(defn- fmt-entry [e]
  (str (or (:path e) "?")
       (when (:line e) (str ":" (:line e)))
       " " (or (:name e) (:kind e))
       " [" (name (or (:severity e) :entry)) "]"
       " score=" (pct (:score e))
       (when-let [rules (seq (keep :rule (:violations e)))]
         (str " rules=" (str/join "," (map name (distinct rules)))))))

(defn- fmt-lint [l]
  (str (or (:path l) "?") (when (:line l) (str ":" (:line l)))
       " [" (name (or (:level l) :info)) "] " (name (or (:rule l) :lint))
       ": " (:message l)
       (when (> (long (or (:delta l) 0)) 1)
         (str " (+" (:delta l) ")"))))

(defn- fmt-family [family]
  (str/join " <-> "
            (map (fn [{:keys [path name]}] (str path ":" name)) family)))

(defn- write-reports!
  [result config-sha profile extra]
  (let [dir report-dir
        top 25
        md (report/render result {:top top})
        js (json/render result)
        ht (html/render result {:top top})
        ed (canonical-edn result)
        summary {:schema-version 1
                 :tool (tool-info)
                 :config-sha256 config-sha
                 :analyze-dir analyze-dir
                 :analysis-profile profile
                 :summary (:summary result)
                 :counts {:queue (count (:queue result))
                          :critical (count (filter #(= :critical (:severity %)) (:queue result)))
                          :warning (count (filter #(= :warning (:severity %)) (:queue result)))
                          :lints (count (:lints result))
                          :errors (count (:errors result))
                          :duplicates (count (:duplicates result))
                          :duplicate-families (count (canonical-duplicate-families (:duplicates result)))
                          :duplicate-defs (count (or (:duplicate-defs result) []))}
                 :reports {:markdown (str dir "/report.md")
                           :json (str dir "/report.json")
                           :html (str dir "/report.html")
                           :edn (str dir "/report.edn")}
                 :extra extra}]
    (doseq [[fname text] [["report.md" md]
                          ["report.json" js]
                          ["report.html" ht]
                          ["report.edn" ed]
                          ["quality-summary.edn" (canonical-edn summary)]]]
      (let [path (str dir "/" fname)]
        (io/make-parents path)
        (spit path text)))
    summary))

(defn- read-baseline []
  (try
    (when (.exists (io/file baseline-path))
      (edn/read-string (slurp baseline-path)))
    (catch Throwable _ ::unreadable)))

(defn- static-context [cfg]
  {:config-sha256 (config-hash cfg)
   :analyze-dir analyze-dir
   :tool (tool-info)
   :analysis-profile static-profile})

(defn- print-gate-findings [verdict]
  (let [{:keys [new worse]} (:queue-diff verdict)
        entries (concat (map #(assoc % :status :new) new)
                        (map #(assoc (:entry %) :status :worse :before-score (:before-score %)) worse))
        top (take 12 entries)
        lints (take 12 (:new-or-worse (:lint-diff verdict)))
        dup-fams (take 20 (:new (:duplicate-diff verdict)))
        dup-defs (:duplicate-defs verdict)]
    (when (seq (:metadata-issues verdict))
      (println "baseline/metadata issues:")
      (doseq [m (:metadata-issues verdict)] (println "  -" m)))
    (when (seq (:errors verdict))
      (println "analyzer errors:")
      (doseq [e (:errors verdict)]
        (println "  -" (:path e) ":" (:error e))))
    (when (seq top)
      (println "new/worse queue entries:")
      (doseq [e top]
        (println " " (if (= :worse (:status e)) "WORSE" "NEW") (fmt-entry e)
                 (when-let [b (:before-score e)] (str "(was " (pct b) ")")))))
    (when (seq lints)
      (println "new/worse warning/error lints:")
      (doseq [l lints] (println " " (fmt-lint l))))
    (when (seq dup-fams)
      (println "new duplicate function families:")
      (doseq [f dup-fams] (println " " (fmt-family f))))
    (when (seq dup-defs)
      (println "duplicate top-level definitions:")
      (doseq [[path names] dup-defs]
        (println " " path (str/join ", " names))))))

(defn- print-delta [verdict]
  (let [q (:queue-diff verdict)
        l (:lint-diff verdict)
        d (:duplicate-diff verdict)]
    (println (str "queue delta: fixed=" (count (:fixed q))
                  " improved=" (count (:improved q))
                  " worse=" (count (:worse q))
                  " new=" (count (:new q))
                  " unchanged=" (:unchanged q)
                  " not-analyzed=" (count (:not-analyzed q))))
    (println (str "lint delta: new-or-worse(warning/error)=" (count (:new-or-worse l))
                  " new-info=" (count (:new-info l))
                  " fixed=" (count (:fixed l))))
    (println (str "duplicate family delta: new=" (count (:new d))
                  " fixed=" (count (:fixed d))
                  " unchanged=" (:unchanged d)
                  " duplicate-top-level-defs=" (count (:duplicate-defs verdict))))))

(defn- cmd-quality [args]
  (let [cfg (load-project-config)]
    (if (:error cfg)
      (do (println "config error:" (:error cfg))
          {:exit 2})
      (let [ctx (static-context cfg)
            result (assoc (analyze cfg static-profile)
                          :duplicate-defs (hygiene/repo-duplicates))
            raw-baseline (read-baseline)
            baseline (when-not (= ::unreadable raw-baseline) raw-baseline)
            verdict (if (= ::unreadable raw-baseline)
                      {:ok? false
                       :checks {:metadata false :errors true :queue true :lints true
                                :duplicates false
                                :duplicate-defs (empty? (:duplicate-defs result))}
                       :metadata-issues [(str baseline-path " is unreadable")] :errors []
                       :unreadable 0
                       :queue-diff {:fixed [] :improved [] :worse [] :new [] :unchanged 0 :not-analyzed []}
                       :lint-diff {:new-or-worse [] :new-info [] :fixed [] :changed []}
                       :duplicate-diff {:new [] :fixed [] :unchanged 0}
                       :duplicate-defs (:duplicate-defs result)}
                      (evaluate-gate baseline result ctx))]
        (write-reports! result (:config-sha256 ctx) static-profile
                        {:command "quality" :gate (:checks verdict) :ok? (:ok? verdict)
                         :duplicate-defs (:duplicate-defs verdict)
                         :duplicate-diff (:duplicate-diff verdict)})
        (println (summary-line result))
        (print-delta verdict)
        (when-let [b baseline]
          (println "since-baseline queue: fixed=" (count (get-in verdict [:queue-diff :fixed]))
                   " improved=" (count (get-in verdict [:queue-diff :improved]))
                   " worse=" (count (get-in verdict [:queue-diff :worse]))
                   " new=" (count (get-in verdict [:queue-diff :new]))))
        (if (:ok? verdict)
          (do (println "QUALITY PASS: no new/worse queue entries or warning/error lints, no new duplicate families or duplicate top-level defs, no analyzer errors, baseline metadata matches.")
              (println "reports: target/metrics/{report.md,report.json,report.html,report.edn,quality-summary.edn}")
              (println "full report: jolt metrics-report | re-baseline: jolt metrics-baseline")
              {:exit 0})
          (do (println "QUALITY FAIL:")
              (print-gate-findings verdict)
              (println "reports: target/metrics/{report.md,report.json,report.html,report.edn,quality-summary.edn}")
              (println "refactor, or after an intentional reviewed baseline update run: jolt metrics-baseline")
              {:exit 1}))))))

(defn- cmd-report [args]
  (let [cfg (load-project-config)]
    (if (:error cfg)
      (do (println "config error:" (:error cfg)) {:exit 2})
      (let [fast? (some #{"--fast"} args)
            no-git? (or fast? (some #{"--no-git"} args))
            no-abstr? (or fast? (some #{"--no-abstractions"} args))
            profile (assoc full-profile :git (not no-git?) :abstractions (not no-abstr?))
            result (analyze cfg profile)
            summary (write-reports! result (config-hash cfg) profile
                                    {:command "report" :gate :not-run})]
        (println (summary-line result))
        (println (str "profile: git=" (:git profile) " abstractions=" (:abstractions profile)))
        (println "reports written: target/metrics/{report.md,report.json,report.html,report.edn,quality-summary.edn}")
        (println "summary:" (canonical-edn (:counts summary)))
        {:exit 0}))))

(defn- cmd-baseline [args]
  (let [cfg (load-project-config)]
    (if (:error cfg)
      (do (println "config error:" (:error cfg)) {:exit 2})
      (let [ctx (static-context cfg)
            result (analyze cfg static-profile)
            new-baseline (baseline-from-result result (:config-sha256 ctx)
                                               {:analyze-dir analyze-dir
                                                :tool (tool-info)
                                                :analysis-profile static-profile})
            raw-old (read-baseline)
            old (when-not (= ::unreadable raw-old) raw-old)
            verdict (when old (evaluate-gate old result ctx))]
        (if (and (.exists (io/file baseline-path)) (= ::unreadable raw-old))
          (do (println "refusing to overwrite unreadable baseline:" baseline-path)
              {:exit 1})
          (if (seq (:errors result))
          (do (println "refusing to write baseline: analyzer errors:" (pr-str (:errors result)))
              {:exit 1})
          (do
            (io/make-parents baseline-path)
            (spit baseline-path (str (baseline-edn new-baseline) "\n"))
            (println (summary-line result))
            (println "wrote" baseline-path
                     "config-sha256" (:config-sha256 new-baseline)
                     "queue" (count (:queue new-baseline))
                     "lints" (count (:lints new-baseline))
                     "duplicate-families" (count (:duplicates new-baseline)))
            (if verdict
              (do (println "relative to previous baseline:")
                  (print-delta verdict)
                  (print-gate-findings verdict))
              (println "no previous baseline; wrote initial baseline"))
            {:exit 0})))))))

(defn- cmd-selftest []
  (require 'holon.quality-test)
  (let [run (resolve 'clojure.test/run-tests)
        res (run 'holon.quality-test)
        bad (+ (long (:fail res)) (long (:error res)))]
    (println "selftest:" (pr-str (select-keys res [:test :pass :fail :error])))
    {:exit (if (zero? bad) 0 1)}))

(def usage
  "Usage: holon.quality <quality|report|baseline|selftest> [options]
  quality           run static gate against quality/metrics-baseline.edn
  report            write full reports to target/metrics (git+abstractions)
                    options: --fast, --no-git, --no-abstractions
  baseline          explicitly refresh quality/metrics-baseline.edn
  selftest          run synthetic quality gate/runner unit tests")

(defn run [args]
  (let [cmd (or (first args) "quality")
        rest-args (rest args)]
    (case cmd
      "quality" (cmd-quality rest-args)
      "report" (cmd-report rest-args)
      "metrics-report" (cmd-report rest-args)
      "baseline" (cmd-baseline rest-args)
      "metrics-baseline" (cmd-baseline rest-args)
      "selftest" (cmd-selftest)
      (do (println "unknown command:" cmd)
          (println usage)
          {:exit 2}))))

(defn -main [& args]
  (let [{:keys [exit]} (run args)]
    (flush)
    (System/exit (long (or exit 0)))))
