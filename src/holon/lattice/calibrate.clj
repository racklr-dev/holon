(ns holon.lattice.calibrate
  "Online probability calibration for binary forecasts: a two-parameter
  logistic recalibration in log-odds space,

      logit(q) = a * logit(p) + b,

  updated by online gradient descent on log loss as outcomes arrive. a = 1,
  b = 0 is the identity (no calibration); a < 1 softens overconfident
  probabilities, a > 1 sharpens underconfident ones, b shifts bias. The
  calibrator only reads forecast probabilities and binary outcomes."
  (:refer-clojure :exclude [update]))

(set! *unchecked-math* true)

(def ^:private eps 1e-9)

(defn make-calibrator
  ([] (make-calibrator {}))
  ([{:keys [a b learning-rate] :or {a 1.0 b 0.0 learning-rate 0.02}}]
   {:a (double a) :b (double b) :lr (double learning-rate) :updates 0}))

(defn- sigmoid ^double [^double x]
  (if (>= x 0.0)
    (/ 1.0 (+ 1.0 (Math/exp (- x))))
    (let [e (Math/exp x)] (/ e (+ 1.0 e)))))

(defn logit ^double [^double p]
  (let [p (max eps (min (- 1.0 eps) p))]
    (Math/log (/ p (- 1.0 p)))))

(defn calibrate
  "Calibrated probability for raw probability `p` under the current mapping."
  ^double [{:keys [^double a ^double b]} ^double p]
  (sigmoid (+ (* a (logit p)) b)))

(defn observe!
  "Update a, b after seeing binary outcome `y` for raw probability `p`.
  Gradient of log loss wrt z = a*logit(p)+b is (q - y), so
  a <- a - lr*(q-y)*logit(p), b <- b - lr*(q-y)."
  [{:keys [^double a ^double b ^double lr] :as cal} ^double p ^long y]
  (let [z (logit p)
        q (sigmoid (+ (* a z) b))
        err (- q (double y))
        ;; keep the slope positive so recalibration never inverts the ranking
        ;; of forecasts (a negative slope maps high p to low q)
        a' (max 0.05 (min 10.0 (- a (* lr err z))))
        b' (max -20.0 (min 20.0 (- b (* lr err))))]
    (assoc cal
           :a a'
           :b b'
           :updates (inc (long (:updates cal))))))

(defn brier
  "Mean Brier score of forecasts (vector of [p y] pairs), optionally
  calibrated with `cal`."
  ([pairs] (brier pairs nil))
  ([pairs cal]
   (let [n (count pairs)]
     (if (zero? n)
       0.0
       (/ (reduce + (for [[p y] pairs]
                      (let [q (if cal (calibrate cal p) p)
                            d (- q (double y))]
                        (* d d))))
          (double n))))))
