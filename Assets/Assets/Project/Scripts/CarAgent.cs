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
    [SerializeField] private Transform bedFrame;

    [Header("Ładunek")]
    [SerializeField] private float cargoSettleTime = 0.5f;
    [SerializeField] private Vector3 cargoPositionObservationScale = Vector3.one;
    [SerializeField] private float cargoVelocityObservationScale = 10f;
    [SerializeField] private float cargoAngularSpeedObservationScale = 5f;
    [SerializeField] private bool logCargoState;
    [SerializeField] private float cargoLogInterval = 1f;
    [SerializeField] private float severeCargoTiltDegrees = 75f;
    [SerializeField] private float cargoTipPenalty = -1f;

    [Header("Środowisko")]
    [SerializeField] private float areaSize = 70f;          // do normalizacji obserwacji
    [SerializeField] private float spawnRange = 20f;        // cel losowany w +-35 m
    [SerializeField] private float minTargetDistance = 5f; // min. odległość celu od startu
    [SerializeField] private float goalRadius = 3f;         // dojazd = odległość < 3 m

    [Header("Nagrody")]
    [SerializeField] private float progressReward = 0.01f;  // za każdy metr zbliżenia
    [SerializeField] private float goalReward = 1f;
    [SerializeField] private float failPenalty = -1f;
    [SerializeField] private float alignmentRewardScale = 0.005f;

    private Rigidbody rb;
    private Transform body;
    private Vector3 startLocalPos;
    private Quaternion startLocalRot;
    private float previousDistance;
    private float previousTargetAlignment;
    private float cargoSettlingUntil;
    private bool cargoObservationsEnabled;
    private float nextCargoLogTime;
    private bool cargoTipPenaltyApplied;

    public override void Initialize()
    {
        rb = car.vehicleRB;
        body = rb.transform;
        car.externalControl = true; // klawiatura wyłączona, steruje agent

        if (alignmentRewardScale < 0f)
        {
            Debug.LogError("Skala nagrody za ustawienie do celu nie może być ujemna.", this);
            enabled = false;
            return;
        }

        bool anyCargoReferenceAssigned =
            cargoRb != null || cargoStartPoint != null || bedFrame != null;
        cargoObservationsEnabled =
            cargoRb != null && cargoStartPoint != null && bedFrame != null;

        if (anyCargoReferenceAssigned && !cargoObservationsEnabled)
        {
            Debug.LogError(
                "Przypisz Rigidbody ładunku, CargoStartPoint i BedFrame albo pozostaw wszystkie puste.",
                this);
            enabled = false;
            return;
        }

        if (cargoObservationsEnabled &&
            (cargoPositionObservationScale.x <= 0f ||
             cargoPositionObservationScale.y <= 0f ||
             cargoPositionObservationScale.z <= 0f ||
             cargoVelocityObservationScale <= 0f ||
             cargoAngularSpeedObservationScale <= 0f ||
             severeCargoTiltDegrees <= 0f ||
             severeCargoTiltDegrees >= 180f ||
             cargoTipPenalty >= 0f))
        {
            Debug.LogError(
                "Skale obserwacji muszą być dodatnie, próg przechyłu w zakresie (0, 180), a kara ujemna.",
                this);
            enabled = false;
            return;
        }

        if (logCargoState && cargoLogInterval <= 0f)
        {
            Debug.LogError("Interwał logowania ładunku musi być większy od zera.", this);
            enabled = false;
            return;
        }

        // Zapamiętujemy pozycję startową auta względem TrainingArea
        startLocalPos = trainingArea.InverseTransformPoint(body.position);
        startLocalRot = Quaternion.Inverse(trainingArea.rotation) * body.rotation;
    }

    public override void OnEpisodeBegin()
    {
        cargoTipPenaltyApplied = false;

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
        previousTargetAlignment = CalculateTargetAlignment();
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

        if (cargoObservationsEnabled)
        {
            Vector3 cargoLocalPosition =
                bedFrame.InverseTransformPoint(cargoRb.worldCenterOfMass);
            Vector3 relativeWorldVelocity =
                cargoRb.GetPointVelocity(cargoRb.worldCenterOfMass)
                - rb.GetPointVelocity(cargoRb.worldCenterOfMass);
            Vector3 cargoLocalVelocity =
                bedFrame.InverseTransformDirection(relativeWorldVelocity);
            Vector3 cargoUpInBed =
                bedFrame.InverseTransformDirection(cargoRb.transform.up);
            Vector3 relativeAngularVelocity =
                bedFrame.InverseTransformDirection(cargoRb.angularVelocity - rb.angularVelocity);

            if (logCargoState && Time.time >= nextCargoLogTime)
            {
                float tiltDegrees = Vector3.Angle(cargoUpInBed, Vector3.up);
                Debug.Log(
                    "Cargo local position: " + cargoLocalPosition.ToString("F2") + " m; " +
                    "relative velocity: " + cargoLocalVelocity.ToString("F2") + " m/s; " +
                    "tilt: " + tiltDegrees.ToString("F1") + " deg; " +
                    "relative angular velocity: " + relativeAngularVelocity.ToString("F2") + " rad/s",
                    this);
                nextCargoLogTime = Time.time + cargoLogInterval;
            }

            sensor.AddObservation(Mathf.Clamp(
                cargoLocalPosition.x / cargoPositionObservationScale.x, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(
                cargoLocalPosition.y / cargoPositionObservationScale.y, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(
                cargoLocalPosition.z / cargoPositionObservationScale.z, -1f, 1f));

            sensor.AddObservation(Mathf.Clamp(
                cargoLocalVelocity.x / cargoVelocityObservationScale, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(
                cargoLocalVelocity.y / cargoVelocityObservationScale, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(
                cargoLocalVelocity.z / cargoVelocityObservationScale, -1f, 1f));

            sensor.AddObservation(cargoUpInBed.x);
            sensor.AddObservation(cargoUpInBed.y);
            sensor.AddObservation(cargoUpInBed.z);

            sensor.AddObservation(Mathf.Clamp(
                relativeAngularVelocity.x / cargoAngularSpeedObservationScale, -1f, 1f));
            sensor.AddObservation(Mathf.Clamp(
                relativeAngularVelocity.z / cargoAngularSpeedObservationScale, -1f, 1f));
        }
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
        float targetAlignment = CalculateTargetAlignment();
        if (distance > goalRadius)
        {
            AddReward(alignmentRewardScale * (targetAlignment - previousTargetAlignment));
        }
        previousTargetAlignment = targetAlignment;
        previousDistance = distance;
        if (MaxStep > 0) AddReward(-0.5f / MaxStep);

        float cargoTiltDegrees = 0f;
        if (cargoObservationsEnabled)
        {
            cargoTiltDegrees = Vector3.Angle(cargoRb.transform.up, bedFrame.up);
            if (cargoTiltDegrees >= severeCargoTiltDegrees)
            {
                if (MaxStep > 0) AddReward(-0.5f / MaxStep);

                if (!cargoTipPenaltyApplied)
                {
                    AddReward(cargoTipPenalty);
                    cargoTipPenaltyApplied = true;
                }
            }
        }

        // Dojazd jest sukcesem tylko wtedy, gdy cylinder nie jest w stanie krytycznego przechyłu.
        if (distance < goalRadius &&
            (!cargoObservationsEnabled || cargoTiltDegrees < severeCargoTiltDegrees))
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

    private float CalculateTargetAlignment()
    {
        Vector3 directionToTarget = target.position - body.position;
        directionToTarget.y = 0f;

        Vector3 vehicleForward = body.forward;
        vehicleForward.y = 0f;

        return Vector3.Dot(vehicleForward.normalized, directionToTarget.normalized);
    }
}