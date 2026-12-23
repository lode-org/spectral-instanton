//! The surfaces of the command line.
//!
//! A program is started once and answers one request after the other. A request
//! is a line with the number of geometries and the number `d` of coordinates,
//! and a line of coordinates for each geometry. The answer is a line for each
//! geometry: the energy, the `d` components of the gradient and the `d²`
//! elements of the Hessian, row by row. After the last request the standard
//! input of the program ends. A program that lets `pes.timeout_s` pass without
//! a line of the answer is given up.

use std::io::{BufRead, BufReader, Write};
use std::path::{self, Path, PathBuf};
use std::process::{Child, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use generic_pes_rate::{GenericPesError, Pes, PesOut};
#[cfg(unix)]
use rustix::process::{kill_process, Pid, Signal};

use crate::input::Potential;

/// How long a program may go on after its pipes are closed, and after it is
/// told to end.
const PATIENCE: Duration = Duration::from_secs(5);

/// A surface that counts what it was asked for and knows why it failed.
pub struct Surface {
    kind: Kind,
    pub calls: usize,
    pub geometries: usize,
    failure: Option<String>,
}

enum Kind {
    Eckart {
        barrier: f64,
        width: f64,
    },
    /// Gone after its first failure.
    Program(Option<Program>),
}

impl Surface {
    /// `directory` is where a program runs.
    pub fn new(potential: &Potential, directory: &Path) -> Result<Self, String> {
        let kind = match potential {
            &Potential::Eckart { barrier, width } => {
                if ![barrier, width].iter().all(|v| v.is_finite() && *v > 0.0) {
                    return Err("pes.barrier and pes.width must be finite and positive".into());
                }
                Kind::Eckart { barrier, width }
            }
            Potential::Command {
                command, timeout_s, ..
            } => {
                let limit = Duration::try_from_secs_f64(*timeout_s)
                    .ok()
                    .filter(|limit| !limit.is_zero())
                    .ok_or("pes.timeout_s must be a positive number of seconds")?;
                Kind::Program(Some(Program::start(command, directory, limit)?))
            }
        };
        Ok(Self {
            kind,
            calls: 0,
            geometries: 0,
            failure: None,
        })
    }

    /// Puts what went wrong with the program in place of what is missing from
    /// its answer.
    pub fn explain(&self, error: GenericPesError) -> GenericPesError {
        match (error, &self.failure) {
            (GenericPesError::Surface(_), Some(failure)) => {
                GenericPesError::Surface(failure.clone())
            }
            (error, _) => error,
        }
    }
}

impl Pes for Surface {
    fn evaluate(&mut self, x: &[f64], n_geom: usize, n_dof: usize, _deriv: u8) -> PesOut {
        let out = match &mut self.kind {
            Kind::Eckart { barrier, width } => eckart(x, *barrier, *width),
            Kind::Program(program) => {
                let Some(running) = program.take() else {
                    return PesOut::default();
                };
                match running.answer(x, n_dof) {
                    Ok((running, out)) => {
                        *program = Some(running);
                        out
                    }
                    Err(failure) => {
                        self.failure = Some(failure);
                        return PesOut::default();
                    }
                }
            }
        };
        self.calls += 1;
        self.geometries += n_geom;
        out
    }
}

fn eckart(x: &[f64], barrier: f64, width: f64) -> PesOut {
    let mut out = PesOut::default();
    for q in x.iter().map(|x| x / width) {
        let (tanh, sech2) = (q.tanh(), q.cosh().powi(-2));
        out.energy.push(barrier * sech2);
        out.gradient.push(-2.0 * barrier / width * sech2 * tanh);
        out.hessian
            .push(2.0 * barrier / width.powi(2) * sech2 * (2.0 * tanh * tanh - sech2));
    }
    out
}

struct Program {
    /// For messages.
    name: String,
    child: Child,
    stdout: Option<BufReader<ChildStdout>>,
    /// The longest wait for a line of an answer.
    limit: Duration,
}

impl Program {
    fn start(command: &[String], directory: &Path, limit: Duration) -> Result<Self, String> {
        let [program, arguments @ ..] = command else {
            return Err("pes.command is empty".into());
        };
        let name = format!("`{}`", command.join(" "));
        // A bare name is looked up in PATH. Whether another relative path
        // would start from the new or the old directory depends on the system.
        let program = if Path::new(program).components().count() > 1 {
            path::absolute(directory.join(program))
        } else {
            Ok(PathBuf::from(program))
        };
        let mut child = program
            .and_then(|program| {
                Command::new(program)
                    .args(arguments)
                    .current_dir(directory)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .spawn()
            })
            .map_err(|error| format!("{name} cannot be started: {error}"))?;
        let stdout = child.stdout.take().map(BufReader::new);
        Ok(Self {
            name,
            child,
            stdout,
            limit,
        })
    }

    /// The answer to one request. The program does not survive an error.
    fn answer(mut self, x: &[f64], d: usize) -> Result<(Self, PesOut), String> {
        let (Some(mut stdin), Some(mut stdout)) = (self.child.stdin.take(), self.stdout.take())
        else {
            return Err(format!("{} has no pipes", self.name));
        };
        let geometries = x.len() / d;
        let request = request(x, d);
        let waited = format!("{} s (pes.timeout_s)", self.limit.as_secs_f64());
        // A program that answers while it reads fills its output before the
        // whole request fits into its input. Both pipes have a thread of their
        // own, because a wait at a pipe has no limit.
        let (sender, written) = mpsc::channel();
        thread::spawn(move || sender.send(stdin.write_all(request.as_bytes()).map(|()| stdin)));
        let (sender, lines) = mpsc::channel();
        let reader = thread::spawn(move || {
            for _ in 0..geometries {
                let mut line = String::new();
                let line = stdout.read_line(&mut line).map(|_| line);
                if sender.send(line).is_err() {
                    break;
                }
            }
            stdout
        });

        let expected = 1 + d + d * d;
        let mut out = PesOut::default();
        for (answered, geometry) in x.chunks_exact(d).enumerate() {
            let line = lines.recv_timeout(self.limit).map_err(|_| {
                format!(
                    "{} wrote no line in {waited} for geometry {} of {geometries}, which is `{}`; the output has to be flushed after each answer",
                    self.name,
                    answered + 1,
                    words(geometry)
                )
            })?;
            let line = line
                .map_err(|error| format!("the answer of {} is unreadable: {error}", self.name))?;
            // The end of the output.
            if line.is_empty() {
                let end = match self.end() {
                    Some(status) => format!("ended with {status}"),
                    None => "closed its output".into(),
                };
                return Err(format!(
                    "{} {end} after {answered} of {geometries} geometries",
                    self.name
                ));
            }
            let mut numbers = Vec::with_capacity(expected);
            for word in line.split_whitespace() {
                numbers.push(word.parse::<f64>().map_err(|_| {
                    format!(
                        "{} wrote {word:?} where a number was expected; messages belong on standard error",
                        self.name
                    )
                })?);
            }
            if numbers.len() != expected {
                return Err(format!(
                    "{} wrote a line of {} numbers instead of {expected} for a geometry: the energy, {d} of the gradient and {} of the Hessian",
                    self.name,
                    numbers.len(),
                    d * d
                ));
            }
            out.energy.push(numbers[0]);
            out.gradient.extend(&numbers[1..=d]);
            out.hessian.extend(&numbers[1 + d..]);
        }
        self.stdout = reader.join().ok();
        if self
            .stdout
            .as_ref()
            .is_some_and(|rest| !rest.buffer().is_empty())
        {
            return Err(format!("{} wrote more lines than geometries", self.name));
        }
        self.child.stdin = match written.recv_timeout(self.limit) {
            Ok(Ok(stdin)) => Some(stdin),
            Ok(Err(_)) => return Err(format!("{} did not read the whole request", self.name)),
            Err(_) => {
                return Err(format!(
                    "{} did not read the whole request in {waited}",
                    self.name
                ))
            }
        };
        Ok((self, out))
    }

    /// Closes the pipes and waits for the end of the program. `None` if it had
    /// to be stopped.
    fn end(&mut self) -> Option<ExitStatus> {
        self.child.stdin = None;
        self.stdout = None;
        let status = self.wait();
        if status.is_some() {
            return status;
        }
        // A program that has started the surface itself, such as `uv run`,
        // passes this signal on. Killed at once it would leave it running.
        #[cfg(unix)]
        if kill_process(Pid::from_child(&self.child), Signal::TERM).is_ok() && self.wait().is_some()
        {
            return None;
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        None
    }

    /// The status of the program if it ends within `PATIENCE`.
    fn wait(&mut self) -> Option<ExitStatus> {
        let start = Instant::now();
        while start.elapsed() < PATIENCE {
            match self.child.try_wait() {
                Ok(None) => thread::sleep(Duration::from_millis(5)),
                Ok(status) => return status,
                Err(_) => break,
            }
        }
        None
    }
}

impl Drop for Program {
    fn drop(&mut self) {
        self.end();
    }
}

fn request(x: &[f64], d: usize) -> String {
    let mut text = format!("{} {d}\n", x.len() / d);
    for geometry in x.chunks_exact(d) {
        text.push_str(&words(geometry));
        text.push('\n');
    }
    text
}

/// Every number has the digits that give it back when it is read.
fn words(geometry: &[f64]) -> String {
    let words: Vec<String> = geometry.iter().map(|value| format!("{value:e}")).collect();
    words.join(" ")
}
