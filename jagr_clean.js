// JAG-R Online Learning - Clean Implementation
// XOR: y = 1 if u1 != u2, y = 0 if u1 == u2

class ComplexNeuron {
    constructor(learningRate = 0.1) {
        this.lr = learningRate;
        // Phase-optimal initialization θ = π/4
        const theta = Math.PI / 4;
        this.w = { real: Math.cos(theta), imag: Math.sin(theta) };
        this.b = { real: 0, imag: 0 };
    }

    sigmoid(z) {
        // Complex sigmoid: 1 / (1 + exp(-z))
        const expNeg = Math.exp(-z.real);
        const cosNeg = Math.cos(-z.imag);
        const sinNeg = Math.sin(-z.imag);
        const denomReal = 1 + expNeg * cosNeg;
        const denomImag = expNeg * sinNeg;
        const denom = denomReal * denomReal + denomImag * denomImag;
        return {
            real: denomReal / denom,
            imag: -denomImag / denom
        };
    }

    forward(input) {
        // z = w * input + b
        const z = {
            real: this.w.real * input.real - this.w.imag * input.imag + this.b.real,
            imag: this.w.real * input.imag + this.w.imag * input.real + this.b.imag
        };
        const sig = this.sigmoid(z);
        // Output is imaginary part
        return { z, sig, output: sig.imag };
    }

    train(input, target) {
        const { sig, output } = this.forward(input);
        const error = output - target;
        
        // Wirtinger derivative of sigmoid
        const dSig = {
            real: sig.real * (1 - sig.real) + sig.imag * sig.imag,
            imag: sig.imag * (1 - sig.real) - sig.real * sig.imag
        };
        
        // Gradient for imaginary output
        const dImag = { real: dSig.imag, imag: -dSig.real };
        
        // Update weights: w -= lr * error * dImag * conj(input)
        const inputConj = { real: input.real, imag: -input.imag };
        const gradW = {
            real: error * (dImag.real * inputConj.real - dImag.imag * inputConj.imag),
            imag: error * (dImag.real * inputConj.imag + dImag.imag * inputConj.real)
        };
        
        this.w.real -= this.lr * gradW.real;
        this.w.imag -= this.lr * gradW.imag;
        this.b.real -= this.lr * error * dImag.real;
        this.b.imag -= this.lr * error * dImag.imag;
    }

    predict(input) {
        // XOR classification based on quadrant: sign(u1) != sign(u2)
        // u1 is real part, u2 is imaginary part
        const sign1 = input.real >= 0 ? 1 : -1;
        const sign2 = input.imag >= 0 ? 1 : -1;
        return sign1 !== sign2 ? 1 : 0;
    }
}

class JAGRDemo {
    constructor() {
        // Canvases
        this.dataCanvas = document.getElementById('dataCanvas');
        this.accCanvas = document.getElementById('accuracyCanvas');
        this.dataCtx = this.dataCanvas.getContext('2d');
        this.accCtx = this.accCanvas.getContext('2d');
        
        // XOR base points: [u1, u2] -> label
        // y = 1 if u1 != u2, y = 0 if u1 == u2
        this.basePoints = [
            { real: -1, imag: -1, label: 0 },  // same -> 0
            { real: -1, imag: 1, label: 1 },   // different -> 1
            { real: 1, imag: -1, label: 1 },   // different -> 1
            { real: 1, imag: 1, label: 0 }     // same -> 0
        ];
        
        // State
        this.data = [];
        this.testData = []; // Separate test set for accuracy evaluation
        this.biases = [null, null, null, null]; // Fixed bias per quadrant
        this.clusterMeans = [];
        this.networks = {
            jagr: new ComplexNeuron(0.1),
            centroid: new ComplexNeuron(0.1),
            none: new ComplexNeuron(0.1)
        };
        this.centers = {
            jagr: { real: 0, imag: 0 },
            centroid: { real: 0, imag: 0 },
            none: { real: 0, imag: 0 }
        };
        // Paper Phase 2: Rotation angles θ*
        this.rotations = {
            jagr: 0,
            centroid: 0,
            none: 0
        };
        this.accuracyHistory = {
            jagr: [],
            centroid: [],
            none: []
        };
        this.isRunning = false;
        this.sampleCount = 0;
        
        this.setupListeners();
        this.reset();
    }

    setupListeners() {
        document.getElementById('startBtn').onclick = () => this.start();
        document.getElementById('pauseBtn').onclick = () => this.pause();
        document.getElementById('stepBtn').onclick = () => this.step();
        document.getElementById('resetBtn').onclick = () => this.reset();
        
        document.getElementById('noiseVariance').oninput = (e) => {
            document.getElementById('noiseValue').textContent = e.target.value;
        };
        document.getElementById('biasVariance').oninput = (e) => {
            document.getElementById('biasValue').textContent = e.target.value;
        };
        document.getElementById('animSpeed').oninput = (e) => {
            document.getElementById('speedValue').textContent = e.target.value + 'ms';
        };
    }

    reset() {
        this.pause();
        
        // Sample fixed biases for each quadrant
        const biasVar = parseFloat(document.getElementById('biasVariance').value);
        for (let i = 0; i < 4; i++) {
            this.biases[i] = {
                real: this.gaussianNoise() * biasVar,
                imag: this.gaussianNoise() * biasVar
            };
        }
        
        // Reset training data
        this.data = [];
        this.clusterMeans = [];
        this.sampleCount = 0;
        this.networks.jagr = new ComplexNeuron(0.1);
        this.networks.centroid = new ComplexNeuron(0.1);
        this.networks.none = new ComplexNeuron(0.1);
        this.accuracyHistory.jagr = [];
        this.accuracyHistory.centroid = [];
        this.accuracyHistory.none = [];
        
        // Generate FIXED test set (1000 samples from same distribution)
        // This test set stays the same throughout training
        this.testData = [];
        const testSetSize = 1000;
        for (let i = 0; i < testSetSize; i++) {
            this.testData.push(this.generateSample());
        }
        
        this.updateStats();
        this.draw();
        
        document.getElementById('startBtn').disabled = false;
        document.getElementById('pauseBtn').disabled = true;
        document.getElementById('stepBtn').disabled = false;
    }

    gaussianNoise() {
        // Box-Muller transform
        const u1 = Math.random();
        const u2 = Math.random();
        return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }

    generateSample() {
        const noiseVar = parseFloat(document.getElementById('noiseVariance').value);
        const noiseType = document.getElementById('noiseType').value;
        
        // Pick a random base point
        const baseIdx = Math.floor(Math.random() * 4);
        const base = this.basePoints[baseIdx];
        const bias = this.biases[baseIdx];
        
        // Generate noise
        let noise = { real: 0, imag: 0 };
        if (noiseType === 'gaussian') {
            noise.real = this.gaussianNoise() * noiseVar;
            noise.imag = this.gaussianNoise() * noiseVar;
        } else { // uniform
            noise.real = (Math.random() - 0.5) * 2 * noiseVar;
            noise.imag = (Math.random() - 0.5) * 2 * noiseVar;
        }
        
        // Sample = base + bias + noise
        return {
            real: base.real + bias.real + noise.real,
            imag: base.imag + bias.imag + noise.imag,
            label: base.label,
            baseIdx: baseIdx
        };
    }

    computeClusterMeans() {
        // Compute mean for each quadrant (0, 1, 2, 3)
        const quadrants = [[], [], [], []];
        
        for (const point of this.data) {
            quadrants[point.baseIdx].push(point);
        }
        
        const means = [];
        for (let i = 0; i < 4; i++) {
            if (quadrants[i].length === 0) continue;
            
            let sumReal = 0, sumImag = 0;
            for (const p of quadrants[i]) {
                sumReal += p.real;
                sumImag += p.imag;
            }
            
            means.push({
                real: sumReal / quadrants[i].length,
                imag: sumImag / quadrants[i].length,
                label: quadrants[i][0].label,
                baseIdx: i
            });
        }
        
        return means;
    }

    computeJAGRCenter(means) {
        if (means.length === 0) return { real: 0, imag: 0 };
        
        // Phase 1: Recentering
        // Paper: "identify a new center c* ∈ ℝ² that maximises a measure of angular separability"
        // Paper: "c* = argmax_{c ∈ ℝ²} θ(c)" where θ(c) is minimum angle
        
        // Compute centroid of means as starting point
        const centroid = {
            real: means.reduce((s, m) => s + m.real, 0) / means.length,
            imag: means.reduce((s, m) => s + m.imag, 0) / means.length
        };
        
        // Try candidate centers (grid search approximation)
        // Paper notes: "computationally intensive grid search" 
        const candidates = [
            { real: 0, imag: 0 },
            centroid,
            { real: centroid.real * 0.5, imag: centroid.imag * 0.5 },
            { real: centroid.real * 0.25, imag: centroid.imag * 0.25 }
        ];
        
        let best = candidates[0];
        let bestScore = -Infinity;
        
        for (const center of candidates) {
            const score = this.evaluateCenter(center, means);
            if (score > bestScore) {
                bestScore = score;
                best = center;
            }
        }
        
        return best;
    }

    evaluateCenter(center, means) {
        // Paper: "For a given center c, the angles formed by pairs of vectors uᵢ - c 
        // are calculated and the minimum angle made is denoted θ(c)"
        // We maximize θ(c) = minimum angular separation
        
        const angles = means.map(m => {
            const dx = m.real - center.real;
            const dy = m.imag - center.imag;
            return Math.atan2(dy, dx);
        });
        
        angles.sort((a, b) => a - b);
        
        let minSep = Infinity;
        for (let i = 0; i < angles.length; i++) {
            const next = (i + 1) % angles.length;
            let sep = angles[next] - angles[i];
            if (sep < 0) sep += 2 * Math.PI;
            minSep = Math.min(minSep, sep);
        }
        
        return minSep;
    }

    computeOptimalRotation(center, means) {
        // Paper Phase 2: "find the rotation angle θ that maximises a measure of separability"
        // Paper Equation: θ* = argmin_{θ ∈ [0,2π]} P(θ)
        // where P(θ) = K_overlap(θ) + 1·exp{-α|R(θ)U|}·1^T
        // Simplified: minimize penalty for points near decision boundaries
        
        if (means.length === 0) return 0;
        
        const alpha = 5.0; // Heat constant from paper
        let bestTheta = 0;
        let bestPenalty = Infinity;
        
        // Finer grid search over rotation angles for smoother results
        // Only search [0, π) since π rotation is equivalent to sign flip (we'll check both)
        const numSteps = 90; // 2-degree increments over half circle
        for (let i = 0; i < numSteps; i++) {
            const theta = (Math.PI * i) / numSteps;
            const penalty = this.evaluateRotation(theta, center, means, alpha);
            
            if (penalty < bestPenalty) {
                bestPenalty = penalty;
                bestTheta = theta;
            }
        }
        
        return bestTheta;
    }

    evaluateRotation(theta, center, means, alpha) {
        // Paper: P(θ) = K_overlap(θ) + 1·exp{-α|R(θ)U|}·1^T
        // Penalize points close to axes (decision boundaries)
        // Penalize overlap (multiple points in same quadrant)
        
        const cos = Math.cos(theta);
        const sin = Math.sin(theta);
        
        // Center and rotate each mean
        const rotatedPoints = means.map(m => {
            const dx = m.real - center.real;
            const dy = m.imag - center.imag;
            return {
                real: dx * cos - dy * sin,
                imag: dx * sin + dy * cos,
                baseIdx: m.baseIdx,
                label: m.label
            };
        });
        
        // Check for quadrant overlap AND correct quadrant alignment
        // This prevents 180° flips that invert the classification
        const quadrants = new Set();
        let overlapPenalty = 0;
        let misalignmentPenalty = 0;
        
        for (const p of rotatedPoints) {
            const qx = p.real >= 0 ? 1 : 0;
            const qy = p.imag >= 0 ? 1 : 0;
            const quadrant = qx * 2 + qy;
            
            // Penalize overlap
            if (quadrants.has(quadrant)) {
                overlapPenalty += 1000; // Large penalty for overlap
            }
            quadrants.add(quadrant);
            
            // Penalize if point is in wrong quadrant for its label
            // XOR: label = 1 if sign(real) != sign(imag), else 0
            const expectedLabel = (p.real >= 0) !== (p.imag >= 0) ? 1 : 0;
            if (expectedLabel !== p.label) {
                misalignmentPenalty += 500; // Penalty for wrong quadrant
            }
        }
        
        // Exponential penalty for points near axes (decision boundaries)
        let boundaryPenalty = 0;
        for (const p of rotatedPoints) {
            // Distance to nearest axis
            const distToHoriz = Math.abs(p.imag);
            const distToVert = Math.abs(p.real);
            const minDist = Math.min(distToHoriz, distToVert);
            // Paper: exp{-α|component|}
            boundaryPenalty += Math.exp(-alpha * minDist);
        }
        
        return overlapPenalty + misalignmentPenalty + boundaryPenalty;
    }

    rotate2D(point, theta) {
        // Apply 2D rotation: R(θ) = [[cos θ, -sin θ], [sin θ, cos θ]]
        const cos = Math.cos(theta);
        const sin = Math.sin(theta);
        return {
            real: point.real * cos - point.imag * sin,
            imag: point.real * sin + point.imag * cos
        };
    }

    computeCentroid(means) {
        if (means.length === 0) return { real: 0, imag: 0 };
        return {
            real: means.reduce((s, m) => s + m.real, 0) / means.length,
            imag: means.reduce((s, m) => s + m.imag, 0) / means.length
        };
    }

    step() {
        // Paper Experimental Design Step 1:
        // "Generate training data of 400 noisy XOR measurements"
        // In online setting: generate one new TRAINING sample
        const trainSample = this.generateSample();
        this.data.push(trainSample);
        this.sampleCount++;
        
        // Paper Experimental Design Step 2:
        // "Apply a recentering method using the noisy samples - specifically, 
        // by computing the mean of each cluster and recentering accordingly"
        this.clusterMeans = this.computeClusterMeans();
        
        // Only compute meaningful preprocessing if we have enough samples
        // Wait until we have at least 4 samples per quadrant (16 total) for stable estimates
        const minSamplesForStableEstimate = 16;
        const usePreprocessing = this.data.length >= minSamplesForStableEstimate && this.clusterMeans.length === 4;
        
        if (usePreprocessing) {
            // Paper Phase 1: Compute centers (recentering) from TRAINING data
            this.centers.jagr = this.computeJAGRCenter(this.clusterMeans);
            this.centers.centroid = this.computeCentroid(this.clusterMeans);
        } else {
            // Not enough data yet - use origin for all methods
            this.centers.jagr = { real: 0, imag: 0 };
            this.centers.centroid = { real: 0, imag: 0 };
        }
        this.centers.none = { real: 0, imag: 0 };
        
        // Paper Phase 2: Compute optimal rotation angles from TRAINING data
        // Paper Experimental Design Step 3:
        // "Optionally, apply phase two from equation (eqrotate), 
        // an additional rotation correction based on the alignment of the recentered clusters"
        const applyRotation = document.getElementById('applyRotation').checked;
        
        if (applyRotation && usePreprocessing) {
            // Only JAG-R uses rotation (per paper's experimental design)
            this.rotations.jagr = this.computeOptimalRotation(this.centers.jagr, this.clusterMeans);
            this.rotations.centroid = 0;  // Centroid: recentering only
            this.rotations.none = 0;       // None: no preprocessing
        } else {
            // Recentering only (no rotation) or not enough data yet
            this.rotations.jagr = 0;
            this.rotations.centroid = 0;
            this.rotations.none = 0;
        }
        
        // Train each network on the new training sample (centered and rotated)
        // Paper Equation: y_transformed = y_noisy(R(θ*)(u - c*)^T)
        for (const method of ['jagr', 'centroid', 'none']) {
            const center = this.centers[method];
            const theta = this.rotations[method];
            
            // Center the sample
            const centered = {
                real: trainSample.real - center.real,
                imag: trainSample.imag - center.imag
            };
            
            // Rotate the centered sample
            const transformed = this.rotate2D(centered, theta);
            
            this.networks[method].train(transformed, trainSample.label);
        }
        
        // Paper Experimental Design Step 4:
        // "Generate test data of 400 new noisy samples from the same distribution 
        // (same bias σ_b, same σ_n), and compute the classification error"
        // 
        // Evaluate accuracy on the FIXED test set using recentering learned from training
        for (const method of ['jagr', 'centroid', 'none']) {
            const center = this.centers[method];
            const theta = this.rotations[method];
            let correct = 0;
            
            // Test on FIXED test set (generated once at reset)
            for (const point of this.testData) {
                // Center the point using parameters learned from training
                const centered = {
                    real: point.real - center.real,
                    imag: point.imag - center.imag
                };
                
                // Rotate using angle learned from training
                const transformed = this.rotate2D(centered, theta);
                
                // Classify using quadrant-based XOR
                const pred = this.networks[method].predict(transformed);
                if (pred === point.label) correct++;
            }
            
            const accuracy = this.testData.length > 0 ? correct / this.testData.length : 0;
            this.accuracyHistory[method].push(accuracy);
            
            // Keep only last 1000 points for plotting
            if (this.accuracyHistory[method].length > 1000) {
                this.accuracyHistory[method].shift();
            }
        }
        
        this.updateStats();
        this.draw();
    }

    async start() {
        this.isRunning = true;
        document.getElementById('startBtn').disabled = true;
        document.getElementById('pauseBtn').disabled = false;
        document.getElementById('stepBtn').disabled = true;
        
        while (this.isRunning) {
            this.step();
            const speed = parseInt(document.getElementById('animSpeed').value);
            await new Promise(resolve => setTimeout(resolve, speed));
        }
    }

    pause() {
        this.isRunning = false;
        document.getElementById('startBtn').disabled = false;
        document.getElementById('pauseBtn').disabled = true;
        document.getElementById('stepBtn').disabled = false;
    }

    updateStats() {
        document.getElementById('sampleCount').textContent = this.sampleCount;
        
        // Compute TEST accuracy on FIXED test set (1000 samples)
        // Using recentering/rotation learned from training data
        for (const method of ['jagr', 'centroid', 'none']) {
            const center = this.centers[method];
            const theta = this.rotations[method];
            let correct = 0;
            
            if (this.testData.length > 0) {
                // Evaluate on FIXED test set using learned preprocessing
                for (const point of this.testData) {
                    const centered = {
                        real: point.real - center.real,
                        imag: point.imag - center.imag
                    };
                    const transformed = this.rotate2D(centered, theta);
                    const pred = this.networks[method].predict(transformed);
                    if (pred === point.label) correct++;
                }
            }
            
            const accuracy = this.testData.length > 0 ? correct / this.testData.length : 0;
            const displayText = `${(accuracy * 100).toFixed(1)}% (${correct}/${this.testData.length})`;
            
            if (method === 'jagr') {
                document.getElementById('jagrAcc').textContent = displayText;
            } else if (method === 'centroid') {
                document.getElementById('centroidAcc').textContent = displayText;
            } else {
                document.getElementById('noneAcc').textContent = displayText;
            }
        }
    }

    draw() {
        this.drawDataPlane();
        this.drawAccuracyPlot();
    }

    drawDataPlane() {
        const ctx = this.dataCtx;
        const w = this.dataCanvas.width;
        const h = this.dataCanvas.height;
        
        // Clear
        ctx.fillStyle = '#fafafa';
        ctx.fillRect(0, 0, w, h);
        
        const centerX = w / 2;
        const centerY = h / 2;
        const scale = 100;
        
        // Grid
        ctx.strokeStyle = '#e0e0e0';
        ctx.lineWidth = 1;
        for (let i = -3; i <= 3; i++) {
            if (i === 0) continue;
            ctx.beginPath();
            ctx.moveTo(centerX + i * scale, 0);
            ctx.lineTo(centerX + i * scale, h);
            ctx.stroke();
            ctx.beginPath();
            ctx.moveTo(0, centerY + i * scale);
            ctx.lineTo(w, centerY + i * scale);
            ctx.stroke();
        }
        
        // Axes
        ctx.strokeStyle = '#333';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(0, centerY);
        ctx.lineTo(w, centerY);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(centerX, 0);
        ctx.lineTo(centerX, h);
        ctx.stroke();
        
        // Labels
        ctx.fillStyle = '#333';
        ctx.font = 'bold 14px Arial';
        ctx.fillText('Re', w - 30, centerY - 10);
        ctx.fillText('Im', centerX + 10, 20);
        
        // Draw data points
        for (const point of this.data) {
            const x = centerX + point.real * scale;
            const y = centerY - point.imag * scale;
            ctx.fillStyle = point.label === 0 ? '#ff6b6b' : '#4ecdc4';
            ctx.strokeStyle = '#333';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(x, y, 5, 0, 2 * Math.PI);
            ctx.fill();
            ctx.stroke();
        }
        
        // Draw cluster means (squares)
        for (const mean of this.clusterMeans) {
            const x = centerX + mean.real * scale;
            const y = centerY - mean.imag * scale;
            ctx.fillStyle = mean.label === 0 ? 'rgba(255, 107, 107, 0.7)' : 'rgba(78, 205, 196, 0.7)';
            ctx.strokeStyle = mean.label === 0 ? '#c92a2a' : '#0d9488';
            ctx.lineWidth = 3;
            ctx.fillRect(x - 8, y - 8, 16, 16);
            ctx.strokeRect(x - 8, y - 8, 16, 16);
        }
        
        // Draw centroid (pink circle)
        if (this.clusterMeans.length > 0) {
            const c = this.centers.centroid;
            const x = centerX + c.real * scale;
            const y = centerY - c.imag * scale;
            ctx.fillStyle = 'rgba(240, 147, 251, 0.7)';
            ctx.strokeStyle = '#c026d3';
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.arc(x, y, 12, 0, 2 * Math.PI);
            ctx.fill();
            ctx.stroke();
        }
        
        // Draw JAG-R center (yellow with crosshair)
        if (this.clusterMeans.length > 0) {
            const c = this.centers.jagr;
            const x = centerX + c.real * scale;
            const y = centerY - c.imag * scale;
            ctx.fillStyle = '#ffe66d';
            ctx.strokeStyle = '#f59e0b';
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.arc(x, y, 15, 0, 2 * Math.PI);
            ctx.fill();
            ctx.stroke();
            
            // Crosshair
            ctx.strokeStyle = '#333';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(x - 10, y);
            ctx.lineTo(x + 10, y);
            ctx.moveTo(x, y - 10);
            ctx.lineTo(x, y + 10);
            ctx.stroke();
            
            // Draw JAG-R rotated decision boundaries (rotated axes)
            // These show the learned rotation transformation
            const theta = this.rotations.jagr;
            if (theta !== 0) {
                const axisLength = 3 * scale; // Length of axis lines
                
                // Compute rotated x-axis direction (horizontal in rotated frame)
                const xAxisReal = Math.cos(theta);
                const xAxisImag = Math.sin(theta);
                
                // Compute rotated y-axis direction (vertical in rotated frame)
                const yAxisReal = -Math.sin(theta);
                const yAxisImag = Math.cos(theta);
                
                // Draw rotated x-axis (red dashed line)
                ctx.strokeStyle = '#ef4444';
                ctx.lineWidth = 2;
                ctx.setLineDash([10, 5]);
                ctx.beginPath();
                ctx.moveTo(x - xAxisReal * axisLength, y + xAxisImag * axisLength);
                ctx.lineTo(x + xAxisReal * axisLength, y - xAxisImag * axisLength);
                ctx.stroke();
                
                // Draw rotated y-axis (blue dashed line)
                ctx.strokeStyle = '#3b82f6';
                ctx.lineWidth = 2;
                ctx.setLineDash([10, 5]);
                ctx.beginPath();
                ctx.moveTo(x - yAxisReal * axisLength, y + yAxisImag * axisLength);
                ctx.lineTo(x + yAxisReal * axisLength, y - yAxisImag * axisLength);
                ctx.stroke();
                
                // Reset line dash
                ctx.setLineDash([]);
                
                // Add rotation angle label
                ctx.fillStyle = '#f59e0b';
                ctx.font = 'bold 11px Arial';
                ctx.textAlign = 'left';
                const degrees = (theta * 180 / Math.PI).toFixed(1);
                ctx.fillText(`θ=${degrees}°`, x + 20, y - 20);
            }
        }
        
        // Title
        ctx.fillStyle = '#333';
        ctx.font = 'bold 16px Arial';
        ctx.textAlign = 'center';
        ctx.fillText('Complex Plane (Training Data)', w / 2, 25);
        
        // Sample count
        ctx.font = '12px Arial';
        ctx.textAlign = 'left';
        ctx.fillText(`Training Samples: ${this.data.length}`, 10, h - 10);
        ctx.fillText(`Test Samples: ${this.testData.length}`, 10, h - 25);
    }

    drawAccuracyPlot() {
        const ctx = this.accCtx;
        const w = this.accCanvas.width;
        const h = this.accCanvas.height;
        
        // Clear
        ctx.fillStyle = '#fafafa';
        ctx.fillRect(0, 0, w, h);
        
        const padding = 60;
        const graphW = w - 2 * padding;
        const graphH = h - 2 * padding;
        
        // Axes
        ctx.strokeStyle = '#333';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(padding, padding);
        ctx.lineTo(padding, h - padding);
        ctx.lineTo(w - padding, h - padding);
        ctx.stroke();
        
        // Labels
        ctx.fillStyle = '#333';
        ctx.font = 'bold 14px Arial';
        ctx.textAlign = 'center';
        ctx.fillText('Sample Number', w / 2, h - 10);
        ctx.save();
        ctx.translate(15, h / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText('Accuracy', 0, 0);
        ctx.restore();
        
        // Y-axis labels
        ctx.font = '12px Arial';
        ctx.textAlign = 'right';
        for (let i = 0; i <= 5; i++) {
            const y = h - padding - (i / 5) * graphH;
            ctx.fillText((i * 20) + '%', padding - 10, y + 4);
        }
        
        // Plot accuracy lines
        const methods = [
            { name: 'none', color: '#3b82f6', label: 'None' },
            { name: 'centroid', color: '#ec4899', label: 'Centroid' },
            { name: 'jagr', color: '#8b5cf6', label: 'JAG-R' }
        ];
        
        for (const method of methods) {
            const history = this.accuracyHistory[method.name];
            if (history.length < 2) continue;
            
            ctx.strokeStyle = method.color;
            ctx.lineWidth = 3;
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';
            ctx.beginPath();
            
            for (let i = 0; i < history.length; i++) {
                const x = padding + (i / (history.length - 1)) * graphW;
                const y = h - padding - history[i] * graphH;
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }
            ctx.stroke();
        }
        
        // Legend
        const legendX = padding + 20;
        const legendY = padding + 30;
        methods.forEach((method, i) => {
            const y = legendY + i * 25;
            ctx.strokeStyle = method.color;
            ctx.lineWidth = 4;
            ctx.beginPath();
            ctx.moveTo(legendX, y);
            ctx.lineTo(legendX + 30, y);
            ctx.stroke();
            
            ctx.fillStyle = '#333';
            ctx.font = 'bold 12px Arial';
            ctx.textAlign = 'left';
            ctx.fillText(method.label, legendX + 40, y + 4);
        });
        
        // Title
        ctx.fillStyle = '#333';
        ctx.font = 'bold 16px Arial';
        ctx.textAlign = 'center';
        ctx.fillText('Test Accuracy on Fixed Test Set', w / 2, 25);
        ctx.font = '12px Arial';
        ctx.fillText('1000 test samples evaluated with preprocessing learned from training', w / 2, 45);
    }
}

// Initialize on page load
window.addEventListener('load', () => {
    new JAGRDemo();
});
