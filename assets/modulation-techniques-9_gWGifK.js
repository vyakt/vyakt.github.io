const e=`---
id: modulation-techniques
title: Modulation Techniques
heroImage: /images/lessons/bandwidth.svg
description: How does a radio carry sound on a wave? Compare changes in amplitude, frequency and phase.
searchDescription: "Compare amplitude, frequency and phase modulation. Follow how a message changes a carrier wave and explore digital methods including ASK, FSK and PSK."
difficulty: intermediate
estimatedReadTime: 45
comparison:
  pros:
    - Enables efficient spectrum utilization
    - Allows long-distance transmission
    - Supports multiplexing of signals
    - Robust to channel impairments
  cons:
    - Increased complexity
    - Higher power consumption
    - Susceptible to interference
    - Requires synchronization
---

# Modulation Techniques

## Prerequisites

You’ll use sine waves, frequency and phase.

## Intuition

### What changes in the wave?

\`\`\`d3
{
  "width": 720,
  "height": 380,
  "code": "const box=d3.select(container);box.selectAll('*').remove();\\nconst mode=box.append('select').attr('aria-label','Modulation').style('background','var(--background)').style('padding','6px');\\nmode.selectAll('option').data(['AM','FM','PM','BPSK','QPSK','16-QAM']).join('option').text(d=>d);\\nconst svg=box.append('svg').attr('viewBox','0 0 700 240').style('width','100%');\\nfunction slider(name,min,max,value,step){const l=box.append('label').style('display','block');const line=l.append('div');const i=l.append('input').attr('aria-label',name).attr('type','range').attr('min',min).attr('max',max).attr('step',step).property('value',value).style('width','100%').on('input',draw);return enabled=>{i.property('disabled',!enabled);line.text(name+' · '+(enabled?i.property('value'):'analog only'));return +i.property('value')}}\\nconst fc=slider('Carrier (Hz)',50,500,100,10),fm=slider('Message (Hz)',1,50,10,1),depth=slider('Modulation index',0,2,.8,.1);\\nconst read=box.append('p').attr('aria-live','polite');\\nfunction draw(){const m=mode.property('value'),analog=['AM','FM','PM'].includes(m),c=fc(true),f=fm(analog),u=depth(analog),tau=2*Math.PI;\\nconst samples=d3.range(1601).map(i=>{const t=i/16000,a=tau*c*t,b=tau*f*t,j=Math.floor(i/200)%8;\\n const symbol=[0,7,14,3,9,2,5,12][j];\\n return m==='AM'?(1+u*Math.sin(b))*Math.cos(a):m==='FM'?Math.cos(a-u*Math.cos(b)):m==='PM'?Math.cos(a+u*Math.sin(b)):m==='16-QAM'?((2*(symbol%4)-3)*Math.cos(a)-(2*Math.floor(symbol/4)-3)*Math.sin(a))/Math.sqrt(10):Math.cos(a+tau*symbol/(m==='QPSK'?4:2));});\\n svg.selectAll('*').remove();\\n svg.append('path').attr('d','M10 112h680').attr('stroke','currentColor').attr('opacity',.35);\\n svg.append('path').attr('d',d3.line().x((v,i)=>10+i*680/1600).y(v=>112-v*34)(samples)).attr('stroke','#098880').attr('stroke-width',2).attr('fill','none');\\n svg.append('text').attr('x',10).attr('y',233).attr('fill','currentColor').text('0 ms');\\n svg.append('text').attr('x',690).attr('y',233).attr('text-anchor','end').attr('fill','currentColor').text('100 ms');\\n read.text(analog?(m==='AM'&&u>1?'Overmodulation. The envelope crosses zero.':m==='FM'?'Peak deviation '+(u*f).toFixed(1)+' Hz.':'Compare the peaks with the spacing between cycles.'):'Eight symbols in 100 ms. Each symbol lasts 12.5 ms.');}\\nmode.on('change',draw);draw();"
}
\`\`\`

Start with AM. Move the modulation index and watch the height of the peaks. Switch to FM and watch the spacing. In PM the message changes the phase.

A carrier lets us place a message in a chosen frequency band. Two stations can share the air by using separate bands. The carrier frequency also affects the antenna size.

## Mathematics

\`\`\`learninglab
{
  "kind": "bandwidth"
}
\`\`\`

### Read the graph

Take an FM signal with a peak deviation of 75 kHz. The highest frequency in the message is 15 kHz.

Carson’s rule estimates the bandwidth as twice the sum of these two frequencies. That gives $2(75+15)=180$ kHz. Lower the deviation to 25 kHz and compare.

### Amplitude Modulation (AM)

Amplitude Modulation is the simplest and oldest modulation technique, where the amplitude of the carrier signal is varied in proportion to the message signal. The modulated signal is expressed as:

$$s_{AM}(t) = [A_c + m(t)] \\cos(2\\pi f_c t)$$

where $m(t)$ is the message signal and $A_c$ is the carrier amplitude. For effective modulation, we require $|m(t)| \\leq A_c$ to ensure the envelope follows the message signal.

The modulation index (or depth) is defined as:

$$\\mu = \\frac{A_m}{A_c}$$

where $A_m$ is the maximum amplitude of the message signal. For proper AM, $\\mu \\leq 1$ to avoid over-modulation.

**Advantages of AM:**
- Simple implementation with minimal hardware
- Easy demodulation using envelope detection
- Two sidebands occupy twice the highest message frequency
- Well-established technology with mature infrastructure

**Disadvantages of AM:**
- Susceptible to amplitude noise and interference
- At full sinusoidal modulation, one third of the transmitted power is in the sidebands
- Requires linear amplifiers to prevent distortion
- Poor performance in fading channels

### Frequency Modulation (FM)

Frequency Modulation encodes the message signal by varying the frequency of the carrier. The instantaneous frequency of the FM signal is:

$$f_i(t) = f_c + \\Delta f \\cdot m(t)$$

where $\\Delta f$ is the frequency deviation. The modulated signal is:

$$s_{FM}(t) = A_c \\cos\\left(2\\pi f_c t + 2\\pi \\Delta f \\int_0^t m(\\tau) d\\tau\\right)$$

The modulation index for FM is defined as:

$$\\beta = \\frac{\\Delta f}{f_m}$$

where $f_m$ is the maximum frequency component of the message signal. Carson's rule provides an approximation for the bandwidth required:

$$B_w \\approx 2(\\Delta f + f_m) = 2f_m(1 + \\beta)$$

**Advantages of FM:**
- Excellent noise immunity and robustness to amplitude variations
- Constant envelope signal allows use of nonlinear amplifiers
- Better audio quality in broadcasting applications

**Disadvantages of FM:**
- Requires wider bandwidth than AM (Carson's rule)
- More complex modulation and demodulation circuitry
- Threshold effect: performance degrades rapidly below a certain SNR
- Higher power consumption than AM

### Phase Modulation (PM)

Phase Modulation varies the phase of the carrier signal in proportion to the message signal:

$$s_{PM}(t) = A_c \\cos(2\\pi f_c t + k_p m(t))$$

where $k_p$ is the phase sensitivity. Phase modulation is closely related to frequency modulation—in fact, FM can be viewed as the derivative of PM. The relationship between PM and FM is:

$$\\Delta f = \\frac{k_p}{2\\pi} \\frac{dm(t)}{dt}$$

PM has similar characteristics to FM but is less commonly used in analog systems due to the [derivative](/topic/derivatives-article) operation required.

### Digital Modulation Techniques

Digital modulation techniques encode binary or multi-bit information onto a carrier signal. The most common digital modulation schemes are:

#### Amplitude Shift Keying (ASK)

ASK represents binary digits by switching the carrier amplitude between two levels:

$$s_{ASK}(t) = \\begin{cases}
A_c \\cos(2\\pi f_c t) & \\text{for bit } 1 \\\\
0 & \\text{for bit } 0
\\end{cases}$$

ASK is simple but highly susceptible to amplitude noise and fading.

#### Frequency Shift Keying (FSK)

FSK encodes binary information by switching between two carrier frequencies:

$$s_{FSK}(t) = \\begin{cases}
A_c \\cos(2\\pi f_1 t) & \\text{for bit } 1 \\\\
A_c \\cos(2\\pi f_2 t) & \\text{for bit } 0
\\end{cases}$$

where $f_1$ and $f_2$ are the two carrier frequencies. FSK is more robust than ASK and is used in applications like modems and wireless systems.

#### Phase Shift Keying (PSK)

PSK encodes information by varying the phase of the carrier:

$$s_{PSK}(t) = A_c \\cos(2\\pi f_c t + \\phi_k)$$

where $\\phi_k$ is one of $M$ possible phase values. For Binary PSK (BPSK), there are two phases: $\\phi_0 = 0$ and $\\phi_1 = \\pi$.

$$s_{BPSK}(t) = \\begin{cases}
A_c \\cos(2\\pi f_c t) & \\text{for bit } 1 \\\\
-A_c \\cos(2\\pi f_c t) & \\text{for bit } 0
\\end{cases}$$

BPSK offers excellent noise immunity and is widely used in satellite communications, GPS, and digital television.

#### Quadrature Amplitude Modulation (QAM)

QAM combines amplitude and phase modulation to encode multiple bits per symbol. The signal is expressed as:

$$s_{QAM}(t) = A_I(t) \\cos(2\\pi f_c t) - A_Q(t) \\sin(2\\pi f_c t)$$

where $A_I(t)$ and $A_Q(t)$ are the in-phase and quadrature amplitude components. QAM can represent $M$ symbols with $\\log_2(M)$ bits per symbol.

For example, 16-QAM uses 16 constellation points to transmit 4 bits per symbol.

QAM is the modulation scheme used in modern wireless systems (4G/5G), digital television, and high-speed data communications due to its excellent spectral efficiency.

## In Practice

### Choosing a modulation scheme

For a fixed symbol rate, 16-QAM carries four bits per symbol. QPSK carries two. More points in the same area leave less room for noise. Compare error rates at the same energy per bit.

With AM, raise the index past one in Intuition. A simple envelope detector will distort the recovered message.

### Modulation Comparison

| Method | What changes? | What limits it? |
|---|---|---|
| AM | Carrier amplitude | Amplitude noise changes the envelope. |
| FM | Instantaneous frequency | Larger deviation takes more bandwidth. |
| PM | Phase | A fast message can cause large frequency swings. |
| ASK | Amplitude levels | Fading can make the levels hard to distinguish. |
| FSK | Tone frequency | The receiver needs to distinguish the tones. |
| BPSK | Two phases | Each symbol carries one bit. |
| QAM | Two carrier components | Closely spaced symbols are easier to confuse. |

### Reading a constellation

The horizontal coordinate measures the in-phase component. The vertical coordinate measures the quadrature component. Distance from the origin gives the amplitude. The angle gives the phase.

BPSK has two opposite points. QPSK spaces four points 90° apart. A 16-QAM constellation has a grid of four rows and four columns.

### Where the symbols sit

\`\`\`plotly
{
  "type": "scatter",
  "title": "Digital Modulation Constellations",
  "xaxis": "In-Phase (I)",
  "yaxis": "Quadrature (Q)",
  "data": [
    {
      "x": [1, -1],
      "y": [0, 0],
      "name": "BPSK",
      "mode": "markers",
      "marker": {"size": 15, "symbol": "circle"}
    },
    {
      "x": [1, 0, -1, 0],
      "y": [0, 1, 0, -1],
      "name": "QPSK",
      "mode": "markers",
      "marker": {"size": 15, "symbol": "square"}
    }
  ]
}
\`\`\`

## Implementation

### Python Implementation of Modulation Techniques

The following Python examples demonstrate how to generate and visualize different modulation techniques:

\`\`\`python
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# Parameters
fs = 1000  # Sampling frequency (Hz)
t = np.linspace(0, 1, fs, endpoint=False)  # Time vector
fc = 100   # Carrier frequency (Hz)
fm = 10    # Message frequency (Hz)

# Message signal (sinusoid)
m_t = np.sin(2 * np.pi * fm * t)

# Carrier signal
carrier = np.cos(2 * np.pi * fc * t)

# Amplitude Modulation
mu = 0.8  # Modulation index
s_am = (1 + mu * m_t) * carrier

# Frequency Modulation
delta_f = 50  # Frequency deviation (Hz)
phase_deviation = 2 * np.pi * delta_f * np.cumsum(m_t) / fs
s_fm = np.cos(2 * np.pi * fc * t + phase_deviation)

# Phase Modulation
kp = np.pi  # Phase sensitivity
s_pm = np.cos(2 * np.pi * fc * t + kp * m_t)

# Binary Phase Shift Keying (BPSK)
bit_sequence = np.array([1, 0, 1, 1, 0, 0, 1, 0])
bit_duration = len(t) // len(bit_sequence)
bits_repeated = np.repeat(bit_sequence, bit_duration)
s_bpsk = (2 * bits_repeated - 1) * carrier

print("Modulation Signals Generated")
print(f"AM Signal - Max: {np.max(s_am):.3f}, Min: {np.min(s_am):.3f}")
print(f"FM Signal - Max: {np.max(s_fm):.3f}, Min: {np.min(s_fm):.3f}")
print(f"PM Signal - Max: {np.max(s_pm):.3f}, Min: {np.min(s_pm):.3f}")
print(f"BPSK Signal - Max: {np.max(s_bpsk):.3f}, Min: {np.min(s_bpsk):.3f}")
\`\`\`

### Count the bits that arrive wrong

Send 200,000 symbols through a simulated channel with Gaussian noise. The receiver rounds each noisy coordinate to the nearest allowed level. Neighboring levels differ by one bit under Gray coding.

Compare the **bit error rate** at the same energy per bit relative to the noise density. Divide each error count by the number of transmitted bits. QPSK carries twice as many bits per symbol as BPSK.

\`\`\`python
import numpy as np

# One real axis for BPSK. QPSK and 16-QAM use two independent axes.
rng = np.random.default_rng(17)
n = 200_000
for name, levels, axes in [("BPSK", 2, 1), ("QPSK", 2, 2), ("16-QAM", 4, 2)]:
    bits = int(np.log2(levels))
    index = rng.integers(0, levels, size=(n, axes))
    symbols = 2 * index - (levels - 1)
    energy_per_bit = (levels**2 - 1) / (3 * bits)
    gray = index ^ (index >> 1)
    noise = rng.normal(size=index.shape)
    for db in [0, 2, 4, 6, 8]:
        sigma = np.sqrt(energy_per_bit / (2 * 10**(db / 10)))
        received = symbols + sigma * noise
        guess = np.rint((received + levels - 1) / 2)
        guess = np.clip(guess, 0, levels - 1).astype(int)
        diff = gray ^ (guess ^ (guess >> 1))
        errors = sum(np.count_nonzero(diff & (1 << j)) for j in range(bits))
        print(name, db, "dB", errors, "errors in", n * axes * bits, "bits")
\`\`\`

At 4 dB, compare the fractions for BPSK and QPSK. They should be close. Each axis of QPSK makes the same binary decision as BPSK here. In 16-QAM each axis has four levels. Noise can push more symbols across a decision boundary.

This experiment assumes perfect timing and a known carrier phase. Try a new random seed to see how much the counts vary.

## Test Yourself

\`\`\`quiz
{
  "id": "bandwidth-quiz",
  "title": "Check your prediction",
  "description": "Try the calculation before you check the answer.",
  "passingScore": 65,
  "feedbackOnPass": "Try a different setting in the chart.",
  "feedbackOnFail": "Change the slider and check the calculation.",
  "questions": [
    {
      "id": "bandwidth-calculation",
      "type": "multiple-choice",
      "question": "What bandwidth does Carson’s rule estimate with 25 kHz deviation and 15 kHz message bandwidth?",
      "options": [
        "40 kHz",
        "50 kHz",
        "80 kHz"
      ],
      "correctAnswer": 2,
      "explanation": "Carson’s rule doubles the sum of the peak deviation and the highest message frequency. Here 2 × (25 + 15) = 80 kHz."
    },
    {
      "id": "radio-0",
      "type": "multiple-choice",
      "question": "What is the primary purpose of modulation in communication systems?",
      "options": [
        "To increase the amplitude of the signal",
        "To shift the signal to a higher frequency for efficient transmission",
        "To reduce the noise in the channel",
        "To compress the data"
      ],
      "correctAnswer": 1,
      "explanation": "Modulation shifts the baseband signal to a higher frequency carrier, enabling efficient transmission over long distances and allowing multiple signals to share the same channel."
    },
    {
      "id": "fm",
      "type": "multiple-choice",
      "question": "Which analog method varies the instantaneous frequency?",
      "options": [
        "AM",
        "QAM",
        "FM"
      ],
      "correctAnswer": 2,
      "explanation": "FM encodes the message in the carrier frequency."
    },
    {
      "id": "radio-2",
      "type": "multiple-choice",
      "question": "What does Carson's Rule describe?",
      "options": [
        "The minimum carrier frequency needed",
        "The bandwidth required for FM modulation",
        "The modulation index for AM",
        "The phase deviation in PM"
      ],
      "correctAnswer": 1,
      "explanation": "Carson's Rule states that the bandwidth required for FM is approximately $B_w \\\\approx 2(\\\\Delta f + f_m)$, where $\\\\Delta f$ is the frequency deviation and $f_m$ is the message bandwidth."
    },
    {
      "id": "radio-3",
      "type": "multiple-choice",
      "question": "How many bits per symbol can 16-QAM transmit?",
      "options": [
        "1 bit",
        "2 bits",
        "4 bits",
        "8 bits"
      ],
      "correctAnswer": 2,
      "explanation": "16-QAM has 16 constellation points, which can represent $\\\\log_2(16) = 4$ bits per symbol. This provides high spectral efficiency."
    },
    {
      "id": "bits",
      "type": "multiple-choice",
      "question": "At 100 symbols per second, what raw bit rate does QPSK support?",
      "options": [
        "100 bits per second",
        "200 bits per second",
        "400 bits per second"
      ],
      "correctAnswer": 1,
      "explanation": "Four possible phases carry two bits per symbol."
    },
    {
      "id": "radio-5",
      "type": "multiple-choice",
      "question": "What is the modulation index for AM?",
      "options": [
        "$\\\\mu = \\\\frac{A_m}{A_c}$",
        "$\\\\mu = \\\\frac{\\\\Delta f}{f_m}$",
        "$\\\\mu = \\\\frac{k_p}{2\\\\pi}$",
        "$\\\\mu = \\\\frac{A_c}{A_m}$"
      ],
      "correctAnswer": 0,
      "explanation": "The modulation index for AM is $\\\\mu = \\\\frac{A_m}{A_c}$, where $A_m$ is the maximum amplitude of the message signal and $A_c$ is the carrier amplitude. For proper AM, $\\\\mu \\\\leq 1$."
    }
  ]
}
\`\`\`

## Summary

Take an FM signal with a peak deviation of 75 kHz. The highest frequency in the message is 15 kHz.

Carson’s rule estimates the bandwidth as twice the sum of these two frequencies. That gives $2(75+15)=180$ kHz. Lower the deviation to 25 kHz and compare.

## Glossary

- **Carrier**. The wave whose properties change with the message.
- **Deviation**. The maximum frequency shift from the carrier in this example.

## References

John G. Proakis and Masoud Salehi, *Digital Communications*. See the chapters on digital modulation and signal detection.

## Related Concepts

Use the [modulation comparison](/compare?mode=modulation) to compare signals. To study how often a receiver makes a wrong decision, revisit [probability](/topic/probability-article).

If the receiver sometimes confuses two symbols, put the transmitted and decoded symbols in a [confusion matrix](/topic/confusion-matrix-article) to see which errors dominate.
`;export{e as default};
