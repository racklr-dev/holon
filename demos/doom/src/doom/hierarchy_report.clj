(ns doom.hierarchy-report
  "Markdown report rendering for the separate hierarchy Doom evaluation."
  (:require [clojure.string :as str]
            [doom.hierarchy-eval-common :as common]))

(defn- header-lines [commit]
  ["# Opt-in hierarchy Doom evaluation (hier)" ""
   (str "- Arm: `" common/arm
        "` (opt-in hierarchy; separate from v5, tuning-r1 and rfn)")
   (str "- Frozen reference: `" common/frozen-path "`")
   (str "- Seeds: " (pr-str common/seeds) ", episodes/seed: "
        common/episodes ", block size: " common/block-size)
   (str "- Source: " (or commit "unknown"))
   "" "## Pooled results" ""
   "| Scenario | n | Mean reward | SD | Mean steps | Reached |"
   "|---|---:|---:|---:|---:|---:|"])

(defn- result-lines [summary sids]
  (for [sid sids
        :let [s (get-in summary [:arms common/arm sid] {})]]
    (format "| %s | %d | %.3f | %.3f | %.1f | %d |"
            (name sid) (long (:n s 0))
            (double (:mean-reward s 0.0)) (double (:sd-reward s 0.0))
            (double (:mean-steps s 0.0)) (long (:reached s 0)))))

(defn- frozen-lines [summary sids]
  (for [sid sids
        [policy cmp] (get-in summary [:frozen-comparisons sid] {})]
    (format "- %s vs `%s`: new %.3f vs frozen %.3f (diff %.3f, paired 95%% CI %.3f..%.3f, reached %d vs %s)"
            (name sid) (name policy)
            (double (:new-mean cmp 0.0)) (double (:frozen-mean cmp 0.0))
            (double (:diff cmp 0.0)) (double (or (:ci-lo cmp) 0.0))
            (double (or (:ci-hi cmp) 0.0))
            (long (:new-reached cmp 0)) (str (:frozen-reached cmp)))))

(defn- structure-line [sid h]
  (let [lv (:levels h {}) spawn (:spawn h {}) st (:stats h {})]
    (format "- %s structure: max-levels %d, final-level-counts %s, relational-step-fraction %.3f, level-2+-fraction %.3f, active-level-fractions %s, final-levels %s; spawns %d splits %d merges %d consolidations %d; spawn-criteria evals %d statuses %s reasons %s candidate-means %s"
            (name sid) (long (:max-level-count lv 0))
            (pr-str (get-in lv [:final :per-seed-level-counts] {}))
            (double (:relational-step-fraction lv 0.0))
            (double (:level2-step-fraction lv 0.0))
            (pr-str (:active-level-fractions lv {}))
            (pr-str (get-in lv [:final :levels] []))
            (long (:spawns st 0)) (long (:splits st 0)) (long (:merges st 0))
            (long (:consolidations st 0))
            (long (:evaluations spawn 0))
            (pr-str (:status-counts spawn {}))
            (pr-str (:reason-counts spawn {}))
            (pr-str (:candidate-means spawn {})))))

(defn- precision-line [sid h]
  (let [pr (:precision h {}) cf (:confidence h {})
        opts (:options h {})]
    (format "- %s precision: raw %.3f effective %.3f gate %.3f positive-fraction %.3f attenuation %s; confidence margin %.3f efe %.3f uncertainty %.3f; active-option-kind-fractions %s selected-option-kinds %s"
            (name sid) (double (:raw-mean pr 0.0))
            (double (:effective-mean pr 0.0))
            (double (:gate-mean pr 0.0))
            (double (:positive-fraction pr 0.0))
            (pr-str (:attenuation-means pr {}))
            (double (:margin-mean cf 0.0))
            (double (:efe-confidence-mean cf 0.0))
            (double (:planning-uncertainty-mean cf 0.0))
            (pr-str (:active-option-kind-fractions opts {}))
            (pr-str (:selected-option-kinds opts {})))))

(defn- dynamics-line [sid h]
  (let [inter (:interrupts h {}) rel (:relabels h {})
        fail (:failures h {}) soj (:sojourn h {})
        dur (get-in h [:levels :final :durations] {})
        ev (:events h {}) hb (:habitual h {})]
    (format "- %s dynamics: interrupts %d causes %s mean-elapsed %.2f, relabels %d (events %d), failures %.2f damage %.2f; sojourn n %d mean %.2f max %d; observed terminations %d mean-duration %.2f max %.2f, final duration posterior mean %.2f max-upper %d; habitual confidence %.3f selectivity %.3f gap %.3f agreement %.3f"
            (name sid) (long (:count inter 0)) (pr-str (:causes inter {}))
            (double (:mean-elapsed inter 0.0))
            (long (:count rel 0)) (long (:events rel 0))
            (double (:failure-count fail 0.0)) (double (:damage-total fail 0.0))
            (long (:n soj 0)) (double (:mean soj 0.0)) (long (:max soj 0))
            (long (:terminations ev 0))
            (double (:mean-termination-duration ev 0.0))
            (double (:max-termination-duration ev 0.0))
            (double (get-in dur [:mean-predictive-mean] 0.0))
            (long (get-in dur [:max-upper-bound] 0))
            (double (:confidence-mean hb 0.0))
            (double (:selectivity-mean hb 0.0))
            (double (:gap-mean hb 0.0))
            (double (:agreement-rate hb 0.0)))))

(defn- hierarchy-lines [diagnostics sids]
  (mapcat (fn [sid]
            (let [h (get-in diagnostics [sid :hierarchy] {})]
              [(structure-line sid h) (precision-line sid h)
               (dynamics-line sid h)]))
          sids))

(defn- runtime-lines [diagnostics sids]
  (for [sid sids
        :let [d (get diagnostics sid {})]]
    (str "- " (name sid) ": progress `"
         (name (get-in d [:learning-diagnostics :progress :status] :unknown))
         "`, capacity `"
         (name (get-in d [:learning-diagnostics :capacity :status] :unknown))
         "`, recommendation `"
         (name (get-in d [:learning-diagnostics :recommendation :action] :none))
         "`; mean drive "
         (format "%.3f" (double (get-in d [:runtime :mean-total-drive] 0.0)))
         ", curiosity "
         (format "%.4f" (double (get-in d [:runtime :mean-curiosity-bonus] 0.0)))
         ", credit "
         (format "%.3f" (double (get-in d [:runtime :mean-credit-reward] 0.0)))
         ", efe-fallback "
         (format "%.3f" (double (get-in d [:runtime :efe-fallback-rate] 0.0))))))

(defn report-lines [summary diagnostics commit]
  (let [sids (vec (sort-by name (keys (get-in summary [:arms common/arm]))))]
    (vec (concat
          (header-lines commit)
          (result-lines summary sids)
          ["" "## Frozen v5 comparisons (new - frozen, paired seeds)" ""]
          (frozen-lines summary sids)
          ["" "## Hierarchy diagnostics" ""]
          (hierarchy-lines diagnostics sids)
          ["" "## Learning and runtime diagnostics" ""]
          (runtime-lines diagnostics sids)
          ["" "No defaults or accepted artifacts were changed; adoption is not automatic."
           "Hierarchy emergence is reported honestly including zero/partial emergence;"
           "rfn used fresh runtimes per episode while this arm persists across episodes."
           ""]))))

(defn report-md [summary diagnostics commit]
  (str (str/join "\n" (report-lines summary diagnostics commit)) "\n"))
