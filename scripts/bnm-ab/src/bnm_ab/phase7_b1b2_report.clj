(ns bnm-ab.phase7-b1b2-report
  "Render human-readable B1/B2 result summaries from their EDN outputs."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]))

(defn- fmt [x]
  (if (nil? x) "  -  " (format "%.5f" (double x))))

(defn- fmt4 [x]
  (if (nil? x) "  -  " (format "%.4f" (double x))))

(defn- fmtp [x]
  (if (nil? x) "   -  " (format "%+7.2f%%" (double x))))

(defn- fmt-delta [m]
  (if m
    (format "%+.5f [%+.5f,%+.5f] win %.3f"
            (double (:mean m)) (double (:lo m)) (double (:hi m))
            (double (:win m)))
    "-"))

(defn- fmt-delta-bss [m]
  (if m
    (format "%+.3f [%+.3f,%+.3f] win %.3f"
            (double (:mean m)) (double (:lo m)) (double (:hi m))
            (double (:win m)))
    "-"))

(defn render-b1 [data]
  (str
   "=== Phase 7 B1: lattice + sequence-expert escalation blend ===\n"
   "blend params: " (pr-str (:blend-params data)) "\n"
   "sequence expert params: " (pr-str (:sequence-expert-params data)) "\n"
   "escalation mapping: exact holon.lattice.eval/escalated? with adapter eval-options (a >= 1.5*b AND a-b >= 0.04*horizon); 5 buckets, pre-eval edges only\n"
   "adoption: no engine defaults changed (feasibility report)\n\n"
   (apply str
          (for [s (:slices data)
                :let [lat (:lattice s)
                      bl (:blend s)
                      dist (:distribution s)
                      edges (:edges s)
                      edges-count (if (map? edges)
                                    (if (:worlds edges)
                                      (reduce + 0 (map #(count (:edges %)) (:worlds edges)))
                                      (count edges))
                                    0)]]
            (str
             "Slice " (:slice s) " | rows " (:rows s) " positives " (:positives s)
             " groups " (:groups s) "\n"
             "  slice-sha256 " (or (:slice-sha256 s) "-") "\n"
             "  edge-history " (pr-str (:edge-history s))
             " | recorded edge entries " edges-count
             " | label-mismatches " (or (:label-mismatches s) "-") "\n"
             "  lattice: BSS raw " (fmtp (:bss-raw lat))
             " cal " (fmtp (:bss-cal lat))
             " | Brier raw " (fmt (:brier-raw lat))
             " cal " (fmt (:brier-cal lat))
             " clim " (fmt (:brier-clim lat)) "\n"
             "           AUC " (fmt (:auc lat)) " AP " (fmt (:ap lat))
             " P@10 " (fmt (:p10 lat)) " R@10 " (fmt (:r10 lat))
             " ECE " (fmt (:ece lat)) "\n"
             "  blend  : BSS raw " (fmtp (:bss-raw bl))
             " cal " (fmtp (:bss-cal bl))
             " | Brier raw " (fmt (:brier-raw bl))
             " cal " (fmt (:brier-cal bl))
             " clim " (fmt (:brier-clim bl)) "\n"
             "           AUC " (fmt (:auc bl)) " AP " (fmt (:ap bl))
             " P@10 " (fmt (:p10 bl)) " R@10 " (fmt (:r10 bl))
             " ECE " (fmt (:ece bl)) "\n"
             "  paired raw (blend-lattice): Brier delta "
             (fmt-delta (get-in s [:paired-raw :brier-delta]))
             " | BSS raw delta "
             (fmt-delta-bss (get-in s [:paired-raw :bss-raw-delta])) "\n"
             "  paired cal (blend-lattice): Brier-cal delta "
             (fmt-delta (get-in s [:paired-cal :brier-cal-delta]))
             " | BSS cal delta "
             (fmt-delta-bss (get-in s [:paired-cal :bss-cal-delta])) "\n"
             "  distribution: CRPS " (fmt (:crps-model dist))
             " coverage80 " (fmt4 (:coverage80 dist))
             " n " (:n dist) " source " (or (:source dist) "lattice forecast samples") "\n\n")))))

(defn render-b2 [data]
  (str
   "=== Phase 7 B2: unified loop over quantized event streams ===\n"
   "token scheme: " (pr-str (dissoc (:token-scheme data) :stage3-subset)) "\n"
   "stage3 subset: " (pr-str (:stage3-subset (:token-scheme data))) "\n"
   "adoption: feasibility report; no engine defaults changed\n\n"
   (apply str
          (for [s (:slices data)
                :let [u (:unified s)
                      h (:hybrid-only s)
                      ex (:extra s)
                      sub (:subset-series ex)
                      edges (:edges s)
                      edges-count (if (map? edges)
                                    (if (:worlds edges)
                                      (reduce + 0 (map #(count (:edges %)) (:worlds edges)))
                                      (count edges))
                                    0)]]
            (str
             "Slice " (:slice s) " | sequences " (:sequences s)
             " tokens " (:tokens s) " eval-tokens " (:eval-tokens s)
             " | recorded edge entries " edges-count "\n"
             "  extra " (pr-str (dissoc ex :subset-series :subset-rule :note))
             (when (:note ex) (str "\n  note " (:note ex)))
             (when sub
               (str "\n  subset-recorded " (count sub) " first "
                    (pr-str (take 3 sub)) " last " (pr-str (take-last 3 sub))))
             "\n"
             "  unified: n " (:n u) " loss " (fmt (:loss u))
             " accuracy " (fmt4 (:accuracy u))
             " ECE " (fmt4 (:ece u))
             " mean-top1-conf " (fmt4 (:mean-top1-confidence u))
             " runtime-ms " (format "%.1f" (double (:runtime-ms u))) "\n"
             "           growths " (:growths u)
             " controller-growths " (:controller-growths u)
             " fine-scopes " (:fine-scopes u)
             " coarse-scopes " (:coarse-scopes u)
             " lattice-nodes " (:lattice-nodes u)
             " forecast-covered " (:forecast-covered u)
             "/" (:forecast-total u)
             " coverage " (if (:forecast-coverage u)
                            (fmt4 (:forecast-coverage u)) "-") "\n"
             "  hybrid : n " (:n h) " loss " (fmt (:loss h))
             " accuracy " (fmt4 (:accuracy h))
             " ECE " (fmt4 (:ece h))
             " mean-top1-conf " (fmt4 (:mean-top1-confidence h))
             " runtime-ms " (format "%.1f" (double (:runtime-ms h))) "\n\n")))))

(defn -main [& _]
  (let [b1-path (System/getenv "BNM_AB_B1_EDN")
        b2-path (System/getenv "BNM_AB_B2_EDN")
        out1 (System/getenv "BNM_AB_B1_TXT")
        out2 (System/getenv "BNM_AB_B2_TXT")
        b1 (edn/read-string (slurp b1-path))
        b2 (edn/read-string (slurp b2-path))
        t1 (render-b1 b1)
        t2 (render-b2 b2)]
    (when out1 (io/make-parents out1) (spit out1 t1))
    (when out2 (io/make-parents out2) (spit out2 t2))
    (print t1) (print t2)
    (System/exit 0)))
