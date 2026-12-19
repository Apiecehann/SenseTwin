# Vented gap work check

```mermaid
flowchart LR
    A[Completed volume histories] --> B[Independent gap increments]
    B -->|Positive stroke work per mechanism| C[Joint prefix check]
    D[Bound work and structural trial] --> C
    C -->|Accept| E[Next gap and shared states]
    C -->|Accept| F[Time stamped outgoing pressure]
    C -->|Reject| G[Keep opening states]
```

Each step supplies one closing volume per tracked gap in stable order. The producer identifies the interaction and whether normal motion or sliding imposed the stroke. No pressure is inferred from traction. The [physical balance](../physics/air_pumping.md) charges all positive stroke work to the corresponding direct-air channel alongside structural work. Returned work earns no credit. A resting stroke can discharge previously attested storage even after separation. The adapter reserves the entire direct-air claim for each pumped pair to prevent competing allocations.

Streaming and replay iterate the same immutable step. Each accepted midpoint pressure describes the interval at the equivalent sphere, with propagation delay and spreading available separately for a stationary receiver. Listener sampling and task integration remain downstream. Failed proposals publish no state or pressure.
