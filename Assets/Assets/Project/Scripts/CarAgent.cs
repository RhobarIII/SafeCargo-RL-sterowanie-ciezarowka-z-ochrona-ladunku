using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;
using UnityEngine.InputSystem;
using Ezereal;

// Agent dojeżdża do losowego celu; w Etapie 2 resetuje też ładunek.
public class CarAgent : Agent
{
    [Header("Referencje")]
    [SerializeField] private EzerealCarController car;
    [SerializeField] private Transform target;
    [SerializeField] private Transform trainingArea;
    [SerializeField] private Rigidbody cargoRb;
    [SerializeField] private Transform cargoStartPoint;

    [Header("Ładunek")]
    [SerializeField] private float cargoSettleTime = 0.5f;

    [Header("Środowisko")]
    [SerializeField] private float areaSize = 70f;          // do normalizacji obserwacji
    [SerializeField] private float spawnRange = 20f;        // cel losowany w +-35 m
    [SerializeField] private float minTargetDistance = 5f; // min. odległość celu od startu
    [SerializeField] private float goalRadius = 3f;         // dojazd = odległość < 3 m

    [Header("Nagrody")]
    [SerializeField] private float progressReward = 0.01f;  // za każdy metr zbliżenia
    [SerializeField] private float goalReward = 1f;
    [SerializeField] private float failPenalty = -1f;

    private Rigidbody rb;
    private Transform body;
    private Vector3 startLocalPos;
    private Quaternion startLocalRot;
    private float previousDistance;
    private float cargoSettlingUntil;

    public override void Initialize()
    {
        rb = car.vehicleRB;
        body = rb.transform;
        car.externalControl = true; // klawiatura wyłączona, steruje agent

        if ((cargoRb == null) != (cargoStartPoint == null))
        {
            Debug.LogError("Przypisz jednocześnie Rigidbody ładunku i CargoStartPoint.", this);
        }

        // Zapamiętujemy pozycję startową auta względem TrainingArea
        startLocalPos = trainingArea.InverseTransformPoint(body.position);
        startLocalRot = Quaternion.Inverse(trainingArea.rotation) * body.rotation;
    }

    public override void OnEpisodeBegin()
    {
        // 1. Reset auta do pozycji startowej
        car.ResetState();
        body.SetPositionAndRotation(trainingArea.TransformPoint(startLocalPos),
                                    trainingArea.rotation * startLocalRot);
        Physics.SyncTransforms();

        // Reset ładunku tylko wtedy, gdy referencje są przypisane (Etap 2).
        if (cargoRb != null && cargoStartPoint != null)
        {
            car.SetInputs(0f, 1f, 0f);
            cargoRb.position = cargoStartPoint.position;
            cargoRb.rotation = cargoStartPoint.rotation;
            cargoRb.linearVelocity = Vector3.zero;
            cargoRb.angularVelocity = Vector3.zero;
            cargoSettlingUntil = Time.time + cargoSettleTime;
            Physics.SyncTransforms();
        }
        else
        {
            cargoSettlingUntil = 0f;
        }

        // 2. Losowy cel, odpowiednio daleko od startu
        Vector3 localTarget;
        do
        {
            localTarget = new Vector3(Random.Range(-spawnRange, spawnRange), 0.5f,
                                      Random.Range(-spawnRange, spawnRange));
        }
        while (Vector2.Distance(new Vector2(localTarget.x, localTarget.z),
                                new Vector2(startLocalPos.x, startLocalPos.z)) < minTargetDistance);
        target.position = trainingArea.TransformPoint(localTarget);

        previousDistance = DistanceToTarget();
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        Vector3 toTarget = body.InverseTransformPoint(target.position);       // cel w układzie auta
        Vector3 localVel = body.InverseTransformDirection(rb.linearVelocity); // prędkość w układzie auta

        sensor.AddObservation(Mathf.Clamp(toTarget.x / areaSize, -1f, 1f)); // 1: cel w prawo(+)/lewo(-)
        sensor.AddObservation(Mathf.Clamp(toTarget.z / areaSize, -1f, 1f)); // 2: cel z przodu(+)/z tyłu(-)
        sensor.AddObservation(localVel.x / 30f);                            // 3: poślizg boczny
        sensor.AddObservation(localVel.z / 30f);                            // 4: prędkość do przodu
        sensor.AddObservation(rb.angularVelocity.y / 3f);                   // 5: szybkość obrotu
        // Razem 5 liczb -> Space Size = 5
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        // Trzymamy pojazd w miejscu, gdy cylinder łagodnie opada na pakę.
        if (Time.time < cargoSettlingUntil)
        {
            car.SetInputs(0f, 1f, 0f);
            return;
        }

        // Gałąź 0: napęd (0 toczenie, 1 gaz, 2 hamulec); gałąź 1: skręt (0 prosto, 1 lewo, 2 prawo)
        int drive = actions.DiscreteActions[0];
        int steer = actions.DiscreteActions[1];

        float acc = drive == 1 ? 1f : 0f;
        float brake = drive == 2 ? 1f : 0f;
        float steerValue = steer == 1 ? -1f : (steer == 2 ? 1f : 0f);
        car.SetInputs(acc, brake, steerValue);

        // Nagroda za postęp i mała kara za czas
        float distance = DistanceToTarget();
        AddReward(progressReward * (previousDistance - distance));
        previousDistance = distance;
        if (MaxStep > 0) AddReward(-0.5f / MaxStep);

        // Dojazd do celu
        if (distance < goalRadius)
        {
            AddReward(goalReward);
            EndEpisode();
            return;
        }

        // Porażka: spadnięcie z płaszczyzny lub przewrócenie auta
        bool fell = trainingArea.InverseTransformPoint(body.position).y < -1f;
        bool flipped = Vector3.Dot(body.up, Vector3.up) < 0.3f;
        if (fell || flipped)
        {
            AddReward(failPenalty);
            EndEpisode();
        }
    }

    // Sterowanie ręczne (Behavior Type = Heuristic Only): W/S/A/D lub strzałki
    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var d = actionsOut.DiscreteActions;
        Keyboard kb = Keyboard.current;
        int drive = 0, steer = 0;
        if (kb != null)
        {
            if (kb.wKey.isPressed || kb.upArrowKey.isPressed) drive = 1;
            else if (kb.sKey.isPressed || kb.downArrowKey.isPressed) drive = 2;
            if (kb.aKey.isPressed || kb.leftArrowKey.isPressed) steer = 1;
            else if (kb.dKey.isPressed || kb.rightArrowKey.isPressed) steer = 2;
        }
        d[0] = drive;
        d[1] = steer;
    }

    private float DistanceToTarget()
    {
        Vector3 d = target.position - body.position;
        d.y = 0f;
        return d.magnitude; // odległość w poziomie
    }
}