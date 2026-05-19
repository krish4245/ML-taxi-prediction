// 3D NYC Taxi Demand Forecaster JS Engine

let scenarioData = {};
let currentScenario = "Weekday Morning Rush";
let currentIndex = 0;
let isPlaying = false;
let playInterval = null;

const zones = ["Manhattan", "Brooklyn", "Queens", "JFK", "LaGuardia"];

// Element Selectors
const slider = document.getElementById("timeline-slider");
const ticksContainer = document.getElementById("slider-ticks");
const playBtn = document.getElementById("play-pause");
const metricTime = document.getElementById("metric-time");
const metricDate = document.getElementById("metric-date");
const metricPred = document.getElementById("metric-pred");
const metricActual = document.getElementById("metric-actual");
const metricError = document.getElementById("metric-error");

// Load predictions data
async function init() {
    try {
        const response = await fetch("predictions.json");
        if (!response.ok) {
            throw new Error("Could not load predictions.json. Please ensure you ran python run.py first.");
        }
        scenarioData = await response.json();
        
        // Setup initial UI
        setupScenarioButtons();
        loadScenario(currentScenario);
        
        // Setup slider event listener
        slider.addEventListener("input", (e) => {
            currentIndex = parseInt(e.target.value);
            renderStep();
            updateActiveTick();
        });
        
        // Setup play button
        playBtn.addEventListener("click", togglePlay);
        
    } catch (err) {
        console.error("Initialization error:", err);
        alert("Predictions file 'predictions.json' is missing. Please run 'python run.py' to generate data and train models first!");
    }
}

// Setup Event Listeners for Scenario buttons
function setupScenarioButtons() {
    document.querySelectorAll(".scen-btn").forEach(btn => {
        btn.addEventListener("click", (e) => {
            // Stop playing if it is
            if (isPlaying) togglePlay();
            
            // Toggle active classes
            document.querySelectorAll(".scen-btn").forEach(b => b.classList.remove("active"));
            e.target.classList.add("active");
            
            currentScenario = e.target.getAttribute("data-scenario");
            currentIndex = 0;
            slider.value = 0;
            
            loadScenario(currentScenario);
        });
    });
}

// Load Scenario data and build ticks
function loadScenario(scenName) {
    const steps = scenarioData[scenName];
    if (!steps) return;
    
    // Clear old ticks
    ticksContainer.innerHTML = "";
    
    // Generate new ticks
    steps.forEach((step, idx) => {
        const tick = document.createElement("span");
        tick.textContent = step.time.replace(" 0", " "); // Simplify e.g. 08:00 AM -> 8:00 AM
        tick.addEventListener("click", () => {
            if (isPlaying) togglePlay();
            currentIndex = idx;
            slider.value = idx;
            renderStep();
            updateActiveTick();
        });
        ticksContainer.appendChild(tick);
    });
    
    renderStep();
    updateActiveTick();
}

// Update highlighting on the slider labels
function updateActiveTick() {
    const ticks = ticksContainer.querySelectorAll("span");
    ticks.forEach((tick, idx) => {
        if (idx === currentIndex) {
            tick.classList.add("active");
        } else {
            tick.classList.remove("active");
        }
    });
}

// Render data step on the map and sidebar
function renderStep() {
    const steps = scenarioData[currentScenario];
    if (!steps) return;
    
    const currentStep = steps[currentIndex];
    
    // 1. Update text metadata
    metricTime.textContent = currentStep.time;
    metricDate.textContent = currentStep.timestamp.split(" ")[0];
    
    // Sum total values
    let totalPred = 0;
    let totalAct = 0;
    
    zones.forEach(zone => {
        totalPred += currentStep.predicted[zone];
        totalAct += currentStep.actual[zone];
    });
    
    metricPred.textContent = totalPred.toLocaleString();
    metricActual.textContent = totalAct.toLocaleString();
    
    // Calculate Error Rate (MAPE)
    const errRate = (Math.abs(totalAct - totalPred) / totalAct) * 100;
    metricError.textContent = errRate.toFixed(2) + "%";
    
    // 2. Animate 3D Columns using Anime.js
    zones.forEach(zone => {
        const actVal = currentStep.actual[zone];
        const predVal = currentStep.predicted[zone];
        
        // Scale demand value to height in pixels (limit height to 170px to fit view)
        // Manhattan gets a scale factor of 0.8 because of its massive size
        // JFK and LaGuardia get 1.5, other zones get 1.2 to be visually distinguishable
        let scale = 1.0;
        if (zone === "Manhattan") scale = 0.7;
        else if (zone === "JFK" || zone === "LaGuardia") scale = 2.0;
        else scale = 1.2;
        
        const actHeight = Math.max(8, actVal * scale);
        const predHeight = Math.max(8, predVal * scale);
        
        // Animate actual column
        anime({
            targets: `#bar-${zone}-actual`,
            height: actHeight + 'px',
            duration: 500,
            easing: 'easeOutElastic(1, .8)'
        });
        
        // Animate predicted column
        anime({
            targets: `#bar-${zone}-pred`,
            height: predHeight + 'px',
            duration: 500,
            easing: 'easeOutElastic(1, .8)'
        });
    });
}

// Play-Pause loop controller
function togglePlay() {
    isPlaying = !isPlaying;
    if (isPlaying) {
        playBtn.textContent = "Pause Simulation";
        playBtn.classList.add("playing");
        
        playInterval = setInterval(() => {
            currentIndex = (currentIndex + 1) % 12;
            slider.value = currentIndex;
            renderStep();
            updateActiveTick();
        }, 1500);
    } else {
        playBtn.textContent = "Play Simulation";
        playBtn.classList.remove("playing");
        clearInterval(playInterval);
    }
}

// Start everything
window.onload = init;
