(ns doom.model-sweep-report
  "Markdown report rendering for the separate model-size sweep."
  (:require [clojure.string :as str]
            [doom.hierarchy-report :as hreport]
            [doom.learning-common :as lc]
            [doom.model-sweep-common :as sc]))

(defn- excerpt [summary label]
  {:arms {lc/hierarchy-arm (get-in summary [:arms label])}
   :frozen-comparisons (get-in summary [:frozen-comparisons label])})

(defn- ordered-labels [summary]
  (let [present (set (keys (:arms summary)))]
    (filterv present
             (mapcat (fn [variant]
                       (map #(sc/arm-label variant %) sc/arm-kinds))
                     sc/all-variant-order))))

(defn- result-rows [summary sids]
  (for [label (ordered-labels summary)
        sid sids
        :let [line (first (hreport/result-lines (excerpt summary label) [sid]))]]
    (str/replace-first line #"^\| " (str "| " label " | "))))

(defn- block-line [label sid blocks]
  (str "- " label " " (name sid) " blocks: "
       (str/join " " (for [[b v] blocks] (format "%s:%.1f" b (double v))))))

(defn- goal-line [label sid d]
  (when-let [g (:goal-blocks d)]
    (format "- %s %s goal-blocks: active-ids %.2f peak-levels %.2f step-mean-levels %.2f peak-sdr-bits %d"
            label (name sid)
            (double (:mean-active-ids g 0.0))
            (double (:mean-peak-goal-levels g 0.0))
            (double (:mean-goal-levels-step g 0.0))
            (long (:max-peak-sdr-bits g 0)))))

(defn- variant-delta-lines [title cmp-map sids]
  (for [label (sort (keys cmp-map))
        sid sids
        :let [d (get-in cmp-map [label sid])]]
    (format "- %s %s %s: diff %.3f (95%% CI %.3f..%.3f, means %.3f vs %.3f)"
            title label (name sid) (double (:diff d 0.0))
            (double (or (:ci-lo d) 0.0)) (double (or (:ci-hi d) 0.0))
            (double (:variant-mean d 0.0))
            (double (:baseline-mean d 0.0)))))

(defn- hf-delta-lines [cmp sids]
  (for [variant (sort-by #(name %) (keys cmp)) sid sids
        :let [d (get-in cmp [variant sid])]]
    (format "- %s %s hierarchy - flat: %.3f (95%% CI %.3f..%.3f, means %.3f vs %.3f)"
            (name variant) (name sid)
            (double (:diff d 0.0))
            (double (or (:ci-lo d) 0.0)) (double (or (:ci-hi d) 0.0))
            (double (:hierarchy-mean d 0.0))
            (double (:flat-mean d 0.0)))))

(defn- frozen-section [summary sids]
  (mapcat (fn [label]
            (concat [(str "### " label)]
                    (hreport/frozen-lines (excerpt summary label) sids)))
          (ordered-labels summary)))

(defn- diagnostics-section [summary diagnostics sids]
  (mapcat (fn [label]
            (concat [(str "### " label)]
                    (hreport/runtime-lines (get diagnostics label {}) sids)
                    (for [sid sids]
                      (block-line label sid
                                  (get-in summary [:arms label sid :block-means] {})))))
          (ordered-labels summary)))

(defn- hierarchy-line [label sid d]
  (let [h (:hierarchy d)
        g (goal-line label sid d)]
    (str (subs (hreport/structure-line sid h) 2)
         " | " (subs (hreport/precision-line sid h) 2)
         " | " (subs (hreport/dynamics-line sid h) 2)
         (when g (str " | " g)))))

(defn- hierarchy-section [diagnostics sids]
  (for [label (filter #(str/ends-with? (name %) "-hierarchy")
                      (sort (keys diagnostics)))
        sid sids]
    (hierarchy-line label sid (get-in diagnostics [label sid] {}))))

(defn- report-prefix [summary commit]
  [(or (:title summary) "# Doom model-size sweep (model-size-sweep)") ""
   (str "- Phase: " (pr-str (:phase summary :screening))
        "; variants: " (pr-str (keys (:variants summary)))
        "; arms: " (pr-str (sort (keys (:arms summary)))))
   (str "- Frozen reference: `" sc/frozen-path "`")
   (str "- Source: " (or commit "unknown"))
   "" "## Screening results" ""
   "| Scenario | Arm | n | Mean reward | SD | Mean steps | Reached |"
   "|---|---|---:|---:|---:|---:|---:|"])

(defn- section-lines [title lines]
  (concat ["" (str "## " title) ""] lines))

(defn- report-mid [summary diagnostics sids]
  (let [bv (or (:baseline-variant summary) :medium)
        bname (name bv)]
    (concat
     (result-rows summary sids)
     (section-lines (str "Variant vs " bname
                         "-flat baseline (variant - " bname
                         ", paired seeds)")
                    (variant-delta-lines (str "vs-" bname)
                                         (:baseline-comparisons summary) sids))
   (section-lines "Frozen v5 comparisons" (frozen-section summary sids))
   (section-lines "Hierarchy vs flat per variant"
                  (hf-delta-lines (:arm-comparisons summary) sids))
   (section-lines "Diagnostics and learning curves"
                  (diagnostics-section summary diagnostics sids))
   (when (seq (:arm-comparisons summary))
     (section-lines "Hierarchy diagnostics"
                    (hierarchy-section diagnostics sids))))))

(defn report-md [summary diagnostics commit]
  (let [label (first (ordered-labels summary))
        sids (vec (sort-by name (keys (get-in summary [:arms label]))))
        lines (concat (report-prefix summary commit)
                      (report-mid summary diagnostics sids)
                      ["" "No defaults or accepted artifacts were changed; adoption is not automatic."])]
    (str (str/join "\n" lines) "\n")))
