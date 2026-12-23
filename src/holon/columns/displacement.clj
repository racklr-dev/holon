(ns holon.columns.displacement
  "Relations between reference frames, as displacements between grid cells.

  `bind` and `unbind` are a direct port from htmresearch
  (projects/relational_memory/relational_memory_experiment.py, Numenta,
  AGPL-3.0), for square modules.

  A thing's place in its parent is the displacement between the two frames:
  take one point, its cell in the child frame and its cell in the parent
  frame, and bind them. The same displacement then converts every other point.
  Displacements add up, so a cup on a table in a room is found by chaining the
  two relations, and moving the table changes one of them.

  Both frames must use the same modules (cell count, scale, orientation). A
  position or a relation across modules is a vector with one cell per module.")

(set! *unchecked-math* true)

(defn- combine ^long [^long n ^long a ^long b ^long sign]
  (+ (* n (mod (+ (quot a n) (* sign (quot b n))) n))
     (mod (+ (rem a n) (* sign (rem b n))) n)))

(defn bind
  "The displacement that leads from cell `from` to cell `to`: to - from."
  ^long [^long cells-per-axis ^long from ^long to]
  (combine cells-per-axis to from -1))

(defn unbind
  "The cell reached from `from` by a displacement: the other half of `bind`."
  ^long [^long cells-per-axis ^long from ^long displacement]
  (combine cells-per-axis from displacement 1))

(defn relate
  "The relation that converts position `from` into position `to`."
  [cells-per-axis from to]
  (mapv #(bind cells-per-axis %1 %2) from to))

(defn convert
  "A position in one frame, as a position in the related frame."
  [cells-per-axis position relation]
  (mapv #(unbind cells-per-axis %1 %2) position relation))

(defn chain
  "One relation for several in a row, such as cup->table then table->room."
  [cells-per-axis relation & more]
  (reduce #(convert cells-per-axis %1 %2) relation more))

(defn inverse
  "The same relation read the other way, such as room->table."
  [cells-per-axis relation]
  (mapv #(bind cells-per-axis % 0) relation))
