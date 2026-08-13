/**
 * Custom TF-IDF Vectorizer and Logistic Regression implementation in TypeScript.
 * Fully loads dataset/news.csv, trains weights at startup,
 * and outputs prediction probabilities along with highest contributing features.
 */

import fs from 'fs';
import path from 'path';

export function preprocessText(text: string): string {
  if (!text) return '';
  let cleaned = text.toLowerCase();
  
  // Strip HTML
  cleaned = cleaned.replace(/<[^>]*>/g, '');
  
  // Strip URLs
  cleaned = cleaned.replace(/https?:\/\/\S+|www\.\S+/g, '');
  
  // Strip e-mails
  cleaned = cleaned.replace(/\S+@\S+/g, '');
  
  // Punctuation to space
  cleaned = cleaned.replace(/[^a-zA-Z0-9\s]/g, ' ');
  
  // Normalize whitespace
  cleaned = cleaned.replace(/\s+/g, ' ').trim();
  
  return cleaned;
}

export interface MLPredictionResult {
  prediction: 'REAL' | 'FAKE';
  confidence: number;
  cleanedText: string;
  contributingWords: { word: string; weight: number; score: number }[];
}

export class TFIDFLogisticRegressionClassifier {
  private vocabulary: string[] = [];
  private idf: Record<string, number> = {};
  private weights: Record<string, number> = {};
  private bias: number = 0;
  private isTrained: boolean = false;
  
  constructor() {}

  // Standard stop words to filter out noisy parameters
  private stopWords = new Set([
    'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are', 'aren', 'as', 'at',
    'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by', 'can', 'co', 'com', 'could',
    'did', 'do', 'does', 'doing', 'down', 'during', 'each', 'few', 'for', 'from', 'further', 'had', 'has', 'have',
    'having', 'he', 'her', 'here', 'hers', 'herself', 'him', 'himself', 'his', 'how', 'i', 'if', 'in', 'into', 'is',
    'it', 'its', 'itself', 'just', 'll', 'm', 'me', 'more', 'most', 'my', 'myself', 'no', 'nor', 'not', 'now', 'o',
    'of', 'on', 'once', 'only', 'or', 'other', 'our', 'ours', 'ourselves', 'out', 'over', 'own', 're', 's', 'same',
    'should', 'so', 'some', 'such', 't', 'than', 'that', 'the', 'their', 'theirs', 'them', 'themselves', 'then',
    'there', 'these', 'they', 'this', 'those', 'through', 'to', 'too', 'under', 'until', 'up', 've', 'very', 'was',
    'we', 'were', 'what', 'when', 'where', 'which', 'while', 'who', 'whom', 'why', 'with', 'won', 'would', 'y', 'you',
    'your', 'yours', 'yourself', 'yourselves'
  ]);

  private tokenize(text: string): string[] {
    return text
      .split(' ')
      .filter(word => word.length > 2 && !this.stopWords.has(word));
  }

  public train(csvPath: string) {
    try {
      if (!fs.existsSync(csvPath)) {
        console.warn(`[ML-TRAIN] Dataset not found at ${csvPath}. Loading heuristic defaults.`);
        this.loadDefaultHeuristicWeights();
        return;
      }

      const csvContent = fs.readFileSync(csvPath, 'utf8');
      const lines = csvContent.split('\n').filter(line => line.trim().length > 0);
      
      // Remove header row
      if (lines.length > 0 && lines[0].startsWith('text,label')) {
        lines.shift();
      }

      const documents: { text: string; clean: string; tokens: string[]; label: number }[] = [];
      const dfMap: Record<string, number> = {};

      // Parse csv lines (account for simple quotes if present)
      lines.forEach(line => {
        let text = '';
        let label = 0;
        
        const lastCommaIndex = line.lastIndexOf(',');
        if (lastCommaIndex !== -1) {
          text = line.substring(0, lastCommaIndex).replace(/^"|"$/g, '').trim();
          label = parseInt(line.substring(lastCommaIndex + 1).trim(), 10);
          if (isNaN(label)) label = 0;
        } else {
          return;
        }

        const clean = preprocessText(text);
        const tokens = this.tokenize(clean);
        documents.push({ text, clean, tokens, label });

        // Document frequency for IDF
        const uniqueTokensInDoc = new Set(tokens);
        uniqueTokensInDoc.forEach(token => {
          dfMap[token] = (dfMap[token] || 0) + 1;
        });
      });

      const N = documents.length;
      if (N === 0) {
        this.loadDefaultHeuristicWeights();
        return;
      }

      // Calculate IDF
      this.vocabulary = Object.keys(dfMap).filter(word => dfMap[word] > 0);
      this.idf = {};
      this.vocabulary.forEach(word => {
        // Smoothing IDF: ln(N / DF)
        this.idf[word] = Math.log((N + 1) / (dfMap[word] + 1)) + 1;
      });

      // Compute TF-IDF Vectors for training
      const X: number[][] = []; // vectors
      const y: number[] = [];   // labels
      
      documents.forEach(doc => {
        const tfIdfVector = this.vectorizeDoc(doc.tokens);
        X.push(tfIdfVector);
        y.push(doc.label);
      });

      // Train Logistic Regression using Batch Gradient Descent
      const numFeatures = this.vocabulary.length;
      const w = new Array(numFeatures).fill(0);
      let b = 0;
      
      const learningRate = 0.5;
      const epochs = 300;

      for (let epoch = 0; epoch < epochs; epoch++) {
        const dW = new Array(numFeatures).fill(0);
        let dB = 0;

        for (let i = 0; i < N; i++) {
          const vector = X[i];
          const label = y[i];

          // Compute prediction f(x) = sigmoid(w.x + b)
          let dotProduct = 0;
          for (let j = 0; j < numFeatures; j++) {
            dotProduct += w[j] * vector[j];
          }
          const z = dotProduct + b;
          const prediction = 1 / (1 + Math.exp(-z));

          // Loss gradient
          const error = prediction - label;
          for (let j = 0; j < numFeatures; j++) {
            dW[j] += error * vector[j];
          }
          dB += error;
        }

        // Apply learning weights updates
        for (let j = 0; j < numFeatures; j++) {
          w[j] = w[j] - (learningRate * dW[j]) / N;
        }
        b = b - (learningRate * dB) / N;
      }

      // Save learned parameters
      this.weights = {};
      this.vocabulary.forEach((word, idx) => {
        this.weights[word] = w[idx];
      });
      this.bias = b;
      this.isTrained = true;
      console.log(`[ML-TRAIN] Trained TF-IDF LogReg successfully in TS on ${N} lines. Vocab size: ${this.vocabulary.length}`);
    } catch (e) {
      console.error('[ML-TRAIN] Error training classifier in TypeScript, loading fallbacks.', e);
      this.loadDefaultHeuristicWeights();
    }
  }

  private vectorizeDoc(tokens: string[]): number[] {
    const vector = new Array(this.vocabulary.length).fill(0);
    if (tokens.length === 0) return vector;

    // Count term frequency
    const tfMap: Record<string, number> = {};
    tokens.forEach(t => {
      tfMap[t] = (tfMap[t] || 0) + 1;
    });

    this.vocabulary.forEach((word, idx) => {
      const count = tfMap[word] || 0;
      const tf = count / tokens.length;
      const idfScore = this.idf[word] || 0;
      vector[idx] = tf * idfScore;
    });

    return vector;
  }

  private loadDefaultHeuristicWeights() {
    this.weights = {
      microchip: -2.1,
      flare: -1.9,
      lemon: -2.3,
      conspiracy: -2.0,
      blackout: -1.8,
      plastic: -1.7,
      cure: -1.5,
      suppressive: -1.6,
      devaluation: -1.2,
      secret: -1.4,
      autism: -1.9,
      radioactive: -1.8,
      water: -1.2,
      nasa: 1.8,
      telemetry: 1.9,
      official: 1.5,
      guidelines: 1.6,
      verify: 1.7,
      scientific: 1.6,
      consensus: 1.7,
      health: 1.2,
      study: 1.4,
      safety: 1.5
    };
    this.bias = 0.2;
    this.isTrained = true;
  }

  public predict(text: string): MLPredictionResult {
    if (!this.isTrained) {
      this.loadDefaultHeuristicWeights();
    }

    const cleaned = preprocessText(text);
    const tokens = this.tokenize(cleaned);

    let z = this.bias;
    const contributingWords: { word: string; weight: number; score: number }[] = [];

    // Count term frequency for input vectorization
    const tfMap: Record<string, number> = {};
    tokens.forEach(t => {
      tfMap[t] = (tfMap[t] || 0) + 1;
    });

    tokens.forEach(word => {
      const weight = this.weights[word];
      if (weight !== undefined) {
        // Calculate contribution TF-IDF for input word
        const count = tfMap[word] || 0;
        const tf = count / Math.max(1, tokens.length);
        const idfScore = this.idf[word] || 1.5; // fallback
        const tfidf = tf * idfScore;
        const contribution = weight * tfidf;
        
        z += contribution;

        if (Math.abs(weight) > 0.1) {
          contributingWords.push({
            word,
            weight: parseFloat(weight.toFixed(4)),
            score: parseFloat(tfidf.toFixed(4))
          });
        }
      }
    });

    // Compute Sigmoid probability
    const probability = 1 / (1 + Math.exp(-z));
    
    // Label 1 is Real, 0 is Fake
    const predictedLabel: 'REAL' | 'FAKE' = probability >= 0.5 ? 'REAL' : 'FAKE';
    const confidence = predictedLabel === 'REAL' ? probability : (1 - probability);

    // Sort contributors by impact magnitude descending
    contributingWords.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));

    return {
      prediction: predictedLabel,
      confidence: parseFloat(confidence.toFixed(4)),
      cleanedText: cleaned,
      contributingWords: contributingWords.slice(0, 5)
    };
  }
}
