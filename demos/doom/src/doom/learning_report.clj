(ns doom.learning-report
  "Markdown report rendering for the separate learning-r2 Doom evaluation."
  (:require [clojure.string :as str]
            [doom.hierarchy-report :as hreport]
            [doom.learning-common :as lc]))

(defn- header-lines [commit]
  ["# Post-review-6 Doom learning evaluation (learning-r2)" ""
   (str "- Arms: `" lc/flat-arm "`, `" lc/hierarchy-arm
        "` (persistent per scenario/seed; separate from v5, tuning-r1, rfn and hierarchy)")
   (str "- Frozen reference: `" lc/frozen-path "`")
   (str "- Seeds: " (pr-str lc/seeds) ", episodes/seed: " lc/episodes
        ", block size: " lc/block-size)
   (str "- Source: " (or commit "unknown"))
   "" "## Pooled results" ""])

(defn- arm-excerpt [summary arm]
  {:arms {lc/hierarchy-arm (get-in summary [:arms arm])}
   :frozen-comparisons (get-in summary [:frozen-comparisons arm])})

(defn- result-lines-by-arm [summary sids]
  (mapcat (fn [arm]
            (concat [(str "### " arm) ""
                     "| Scenario | n | Mean reward | SD | Mean steps | Reached |"
                     "|---|---:|---:|---:|---:|---:|"]
                    (hreport/result-lines (arm-excerpt summary arm) sids)
                    [""]))
          lc/arms))

(defn- frozen-lines-by-arm [summary sids]
  (mapcat (fn [arm]
            (concat [(str "### " arm)]
                    (hreport/frozen-lines (arm-excerpt summary arm) sids)))
          lc/arms))

(defn- paired-arm-lines [summary sids]
  (for [sid sids
        :let [c (get-in summary [:arm-comparisons sid] {})]]
    (format "- %s hierarchy - flat: %.3f (paired 95%% CI %.3f..%.3f; means %.3f vs %.3f; reached %d vs %d)"
            (name sid) (double (:diff c 0.0))
            (double (or (:ci-lo c) 0.0)) (double (or (:ci-hi c) 0.0))
            (double (:hierarchy-mean c 0.0)) (double (:flat-mean c 0.0))
            (long (:hierarchy-reached c 0)) (long (:flat-reached c 0)))))

(defn- runtime-lines-by-arm [diagnostics sids]
  (mapcat (fn [arm]
            (concat [(str "### " arm)]
                    (hreport/runtime-lines (get diagnostics arm {}) sids)))
          lc/arms))

(defn- block-parts [blocks]
  (for [[b e] blocks]
    (format "%s:%.1f(%d/%d)" b (double (:mean-reward e 0.0))
            (long (:reached e 0)) (long (:n e 0)))))

(defn- block-lines-by-arm [diagnostics sids]
  (for [arm lc/arms sid sids
        :let [bc (get-in diagnostics [arm sid :block-curves] {})]]
    (str "- " arm " " (name sid) " 12-episode blocks mean(reached/n): "
         (str/join " " (block-parts bc)))))

(defn- goal-block-line [sid d]
  (let [g (:goal-blocks d)]
    (when g
      (format "- %s goal-blocks: episodes %d, active IDs %.2f archived %.2f, final/peak goal levels %.2f/%.2f, step-mean levels %.2f, step-mean/peak SDR bits %.2f/%d, goal-level-step-fraction %.3f"
              (name sid) (long (:episodes g 0))
              (double (:mean-active-ids g 0.0))
              (double (:mean-archived-ids g 0.0))
              (double (:mean-goal-levels-final g 0.0))
              (double (:mean-peak-goal-levels g 0.0))
              (double (:mean-goal-levels-step g 0.0))
              (double (:mean-sdr-bits-step g 0.0))
              (long (:max-peak-sdr-bits g 0))
              (double (:goal-level-step-fraction g 0.0))))))

(defn- hierarchy-lines [diagnostics sids]
  (let [hdiag (get diagnostics lc/hierarchy-arm {})]
    (mapcat (fn [sid]
              (let [d (get hdiag sid {})
                    h (:hierarchy d)
                    gb (goal-block-line sid d)]
                (cond-> [(hreport/structure-line sid h)
                         (hreport/precision-line sid h)
                         (hreport/dynamics-line sid h)]
                  gb (conj gb))))
            sids)))

(defn- append-section [lines [title body]]
  (into (into lines ["" (str "## " title) ""]) body))

(defn learning-report-md [summary diagnostics commit]
  (let [sids (vec (sort-by name (keys (get-in summary [:arms lc/hierarchy-arm]))))
        sections
        [["Frozen v5 comparisons (arm - frozen, paired seeds)"
          (frozen-lines-by-arm summary sids)]
         ["Paired arm comparison (hierarchy - flat, paired seeds)"
          (paired-arm-lines summary sids)]
         ["Learning and runtime diagnostics"
          (runtime-lines-by-arm diagnostics sids)]
         ["Block learning curves"
          (block-lines-by-arm diagnostics sids)]
         ["Hierarchy diagnostics (sensorimotor-hierarchy)"
          (hierarchy-lines diagnostics sids)]]
        head (vec (concat (header-lines commit)
                          (result-lines-by-arm summary sids)))
        lines (reduce append-section head sections)]
    (str (str/join "\n" lines)
         "\n\nNo defaults or accepted artifacts were changed; adoption is not automatic.\n")))
