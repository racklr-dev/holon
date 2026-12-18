(ns bnm-ab.phase7-run
  "Phase 7 CLI entry point: newsroom-like digest writer, B1/B2 runners, and
  Stage 3 challenge report.

  CLI: jolt -m bnm-ab.phase7-run --mode {newsroom|b1|b2|stage3-report}"
  (:require [bnm-ab.b1 :as b1]
            [bnm-ab.b2 :as b2]
            [bnm-ab.newsroom-stream :as news]
            [bnm-ab.phase7-report :as report]
            [clojure.java.io :as io]
            [clojure.string :as str]))

(set! *unchecked-math* true)

(defn- write-edn! [path data]
  (when path
    (let [f (io/file path)]
      (when-let [parent (.getParentFile f)] (.mkdirs parent))
      (spit path (pr-str data))))
  path)

(defn- out-path [filename]
  (or (System/getenv "BNM_AB_PHASE7_OUT")
      (when-let [w (System/getenv "BNM_AB_PHASE7_WORK")]
        (str w "/" filename))
      (str "/tmp/" filename)))

(defn- parse-mode [args]
  (or (loop [xs (vec args)]
        (when (seq xs)
          (let [a (first xs)]
            (cond
              (str/starts-with? a "--mode=") (subs a 7)
              (= a "--mode") (second xs)
              :else (recur (rest xs))))))
      (System/getenv "BNM_AB_PHASE7_MODE")
      "all"))

(defn run-newsroom []
  (let [g (news/generate)
        path (or (System/getenv "BNM_AB_NEWSROOM_OUT")
                 (str (out-path "newsroom-like.tsv")))
        _ (news/write-canonical! g path)
        f (io/file path)]
    (println "newsroom-like canonical TSV" path
             "bytes" (.length f)
             "bins" (count (:bins g))
             "sources" (count (:bins-by-source g))
             "nodes" (count (:nodes news/structure))
             "channels" news/C)
    {:mode "newsroom"
     :path path
     :bytes (.length f)
     :seed news/seed
     :bins (count (:bins g))
     :meta (:meta g)}))

(defn -main [& args]
  (let [mode (parse-mode args)
        res (case mode
              "newsroom" (run-newsroom)
              "b1" (let [r (b1/run :mode (or (System/getenv "BNM_AB_PHASE7_MODE") "all"))
                         p (out-path "phase7-b1.edn")]
                     (write-edn! p r)
                     (println "wrote" p)
                     r)
              "b2" (let [r (b2/run :mode (or (System/getenv "BNM_AB_PHASE7_MODE") "all"))
                         p (out-path "phase7-b2.edn")]
                     (write-edn! p r)
                     (println "wrote" p)
                     r)
              "stage3-report" (report/run
                               :challenge-dir (or (System/getenv "BNM_AB_CHALLENGE_DIR")
                                                  "/tmp/stage3-challenge")
                               :out-edn (System/getenv "BNM_AB_PHASE7_STAGE3_REPORT_EDN")
                               :out-txt (System/getenv "BNM_AB_PHASE7_STAGE3_REPORT_TXT"))
              (throw (ex-info "unknown mode" {:mode mode})))]
    (when (not= mode "stage3-report")
      (println "done mode" mode))
    (flush)
    (System/exit 0)))
