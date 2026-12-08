# Scene definitions

One-sentence responsibility: define an object or scene as a graph of generic elements and junctions, with the calibration values that make its rendered pressure match the intended physical object.

The framework owns physics; the scene owns the object. A scene definition is an `AssemblySpec` plus the calibration values that a generic element cannot infer: which edge condition, how much support loss, which radiation weighting, how a port is normalized. This is the layer where a legacy `shape` name is allowed to appear; the compiler never reads it.

```mermaid
flowchart TD
  SHAPE["evidence: shape · dims · material"] --> TEMPLATE["scene template"]
  TEMPLATE --> SPEC["AssemblySpec"]
  SPEC --> FRAME["framework compiler"]
  FRAME --> BANK["ModalBank"]
  BANK --> PARITY{"pressure parity?"}
  PARITY -->|pass| ROUTE["scene uses the graph"]
  PARITY -->|fail| LEGACY["scene stays on the legacy path"]
```

## Flat plate

`flat_plate_scene` is the first migrated object. It builds one `plate` element and sets a `PlateProfile`:

- the edge condition (free or clamped);
- the support loss added to the material loss;
- the velocity fraction and radiation efficiency of the surface;
- the legacy weighting and pressure normalization used by the scene;
- the port normalization factor.

The framework's `plate` element knows none of these as a shape; it applies the profile to its Kirchhoff modes. The resulting bank uses unit modal mass, and its pickups and gains are scaled so the existing kernels see the same physical products as the legacy bank. The parity test compares rendered pressure, not bank field names.

## Migration rule

A scene moves from the legacy path to the graph only after its template passes a rendered-pressure parity test against the legacy model. Until then the legacy path remains the fallback. When every scene has moved and the external audit passes, the legacy shape dispatch can be removed.

A scene template may be calibrated to a specific object; that is expected. The framework must stay free of object names, object-specific conditionals and scene-specific constants.
